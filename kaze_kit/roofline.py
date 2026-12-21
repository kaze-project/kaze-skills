"""Unified Multi-Engine + 4-Modal Physical Roofline & Amdahl Convergence Analyzer.

Scores every operator against calibrated modal physical ceilings rather than a flat cutoff:
  1. Modal physical ceilings from `.kaze/machine.toml` (`[bandwidth]` and per-tier sections)
     + `.kaze/hw_profile.json` (`kaze-kit calibrate`):
     - `streaming` (contiguous VRAM/DRAM/PCIe): >= 90% SOL
     - `small_m_tc` (measured cuBLASLt/CUTLASS ceiling at exact shape): >= 85% SOL
     - `constrained` (`random_gather` / `occupancy` / `nvme_random_4k` / `dram_joint`): >= 85% of regime ceiling
     - `fuse_only` (saturated glue ops): banned from standalone tuning
  2. Amdahl recoverable end-to-end gain ranking:
     delta_recoverable_i = share_i * max(0, 1 - floor_i / actual_i)
     Stage converges (pivot to `kaze-explore`) only when ALL non-closed, non-glue recoverable
     residual (including sub-1% tiny ops) sums to < 5.0% AND fusable glue < 10% AND sync bubble < 10%.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import tomllib
from typing import Any

MODAL_CLOSE_THRESHOLDS: dict[str, float] = {
    "streaming": 0.90,
    "small_m_tc": 0.85,
    "constrained": 0.85,
    "dram_joint": 0.90,
}

MIN_OP_RECOVERABLE_PCT = 1.0
STAGE_CONVERGE_RECOVERABLE_PCT = 5.0
MIN_FLOOR_GAP_MS = 0.05


@dataclasses.dataclass
class OpAssessment:
    name: str
    modality: str
    engine: str
    actual_ms: float
    floor_ms: float
    sol_pct: float
    share_pct: float
    recoverable_e2e_pct: float
    verdict: str
    action: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_machine_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing hardware calibration file: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_hw_profile_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing GPU hardware profile: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_machine_bandwidths(raw: dict[str, Any]) -> dict[str, Any]:
    """Map `kaze-edge calibrate` `[bandwidth]` 8-key schema into normalized tier sections."""
    merged = json.loads(json.dumps(raw))
    bw = merged.get("bandwidth")
    if isinstance(bw, dict):
        gpu = dict(merged.get("gpu", {}))
        host = dict(merged.get("host", {}))
        pcie = dict(merged.get("pcie", {}))
        nvme = dict(merged.get("nvme", {}))

        if bw.get("vram_gbps") is not None:
            gpu.setdefault("vram_read_gbps", float(bw["vram_gbps"]))
        if bw.get("dram_all_numa_gbps") is not None:
            host.setdefault("dram_gbps", float(bw["dram_all_numa_gbps"]))
        elif bw.get("dram_gpu_local_gbps") is not None:
            host.setdefault("dram_gbps", float(bw["dram_gpu_local_gbps"]))
        if bw.get("dram_gpu_local_gbps") is not None:
            host.setdefault("dram_gpu_local_gbps", float(bw["dram_gpu_local_gbps"]))
        if bw.get("cpu_moe_overlap_gbps") is not None:
            host.setdefault("cpu_overlap_gbps", float(bw["cpu_moe_overlap_gbps"]))
        if bw.get("pcie_h2d_solo_gbps") is not None:
            pcie.setdefault("h2d_solo_gbps", float(bw["pcie_h2d_solo_gbps"]))
        if bw.get("pcie_h2d_overlap_gbps") is not None:
            pcie.setdefault("h2d_overlap_gbps", float(bw["pcie_h2d_overlap_gbps"]))
        if bw.get("nvme_odirect_read_gbps") is not None:
            nvme.setdefault("seq_read_gbps", float(bw["nvme_odirect_read_gbps"]))
        if bw.get("nvme_odirect_write_gbps") is not None:
            nvme.setdefault("seq_write_gbps", float(bw["nvme_odirect_write_gbps"]))

        merged["gpu"] = gpu
        merged["host"] = host
        merged["pcie"] = pcie
        merged["nvme"] = nvme
    return merged


def load_hardware_ceilings(
    machine_path: Path | None = None,
    hw_profile_path: Path | None = None,
) -> dict[str, Any]:
    """Merge optional `machine.toml` (host/PCIe/NVMe/runtime) and `hw_profile.json` (GPU 4-modal microarch)."""
    merged: dict[str, Any] = {}
    if machine_path is not None:
        merged = _normalize_machine_bandwidths(load_machine_toml(machine_path))
    if hw_profile_path is not None:
        hp = load_hw_profile_json(hw_profile_path)
        gpu = dict(merged.get("gpu", {}))
        dev = hp.get("device", {})
        rw = hp.get("vram_bw_by_rw_gbps", {})
        ma = hp.get("microarch", {})
        ws = hp.get("working_set_sweep", [])
        if isinstance(rw, dict) and rw:
            gpu["vram_bw_by_rw_gbps"] = rw
            if "1.000" in rw:
                gpu["vram_read_gbps"] = float(rw["1.000"])
            if "0.000" in rw:
                gpu["vram_write_gbps"] = float(rw["0.000"])
        if isinstance(ws, list) and ws:
            l2_warm = [float(p["read_warm_gbps"]) for p in ws if isinstance(p, dict) and p.get("read_warm_gbps")]
            if l2_warm:
                gpu["l2_read_gbps"] = max(l2_warm)
        if dev.get("sm_count"):
            gpu["sm_count"] = int(dev["sm_count"])
        if dev.get("l2_bytes"):
            gpu["l2_bytes"] = int(dev["l2_bytes"])
        if dev.get("sm_arch"):
            gpu.setdefault("sm", str(dev["sm_arch"]))
        if ma.get("gather_vram_effective_gbps"):
            gpu["random_gather_gbps"] = float(ma["gather_vram_effective_gbps"])
        if ma.get("graph_node_overhead_us") is not None:
            gpu["graph_node_overhead_us"] = float(ma["graph_node_overhead_us"])
        if ma.get("launch_overhead_us") is not None:
            gpu["launch_overhead_us"] = float(ma["launch_overhead_us"])
        gemm_sol = hp.get("gemm_sol_tflops", {})
        if isinstance(gemm_sol, dict) and gemm_sol:
            gpu["gemm_sol_tflops"] = gemm_sol
            bf16_pts = gemm_sol.get("bf16", {}).get("gemm", [])
            if bf16_pts:
                gpu.setdefault("bf16_tflops", max(float(p["tflops"]) for p in bf16_pts))
        merged["gpu"] = gpu
    if not merged:
        raise ValueError("Provide at least one of --machine (.kaze/machine.toml) or --hw-profile (.kaze/hw_profile.json).")
    return merged


def _safe_div_ms(bytes_count: float, gbps: float) -> float:
    return (bytes_count / (gbps * 1e6)) if (bytes_count > 0 and gbps > 0) else 0.0


def _interp_vram_bw_gbps(machine: dict[str, Any], read_frac: float) -> float:
    gpu = machine.get("gpu", {})
    rf = max(0.0, min(1.0, read_frac))
    rw_map = gpu.get("vram_bw_by_rw_gbps")
    if isinstance(rw_map, dict) and rw_map:
        pts = sorted((float(k), float(v)) for k, v in rw_map.items() if float(v) > 0)
        if pts:
            if rf <= pts[0][0]:
                return pts[0][1]
            if rf >= pts[-1][0]:
                return pts[-1][1]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                if x0 <= rf <= x1 and x1 > x0:
                    t = (rf - x0) / (x1 - x0)
                    return y0 + t * (y1 - y0)
    read_bw = float(gpu.get("vram_read_gbps", gpu.get("dram_read_gbps", 500.0)) or 0.0)
    write_bw = float(gpu.get("vram_write_gbps", read_bw * 0.80) or 0.0)
    return rf * read_bw + (1.0 - rf) * write_bw


def _lookup_gemm_tflops(gpu: dict[str, Any], spec: dict[str, Any]) -> tuple[float | None, bool]:
    """Return `(tflops, needs_calibration)` without silently falling back to a bogus 150 TFLOPS."""
    if spec.get("calibrated_tflops"):
        val = float(spec["calibrated_tflops"])
        return (val if val > 0 else None), (val <= 0)
    gemm_sol = gpu.get("gemm_sol_tflops", {})
    dtype = str(spec.get("dtype", "bf16")).lower()
    pts = gemm_sol.get(dtype, {}).get("gemm", []) if isinstance(gemm_sol, dict) else []
    if pts:
        ordered = sorted((float(p["m"]), float(p["tflops"])) for p in pts if "m" in p and "tflops" in p and float(p["tflops"]) > 0)
        if ordered:
            m_val = spec.get("gemm_m", spec.get("mma_m"))
            if m_val is None:
                return max(t for _, t in ordered), False
            m = float(m_val)
            if m <= ordered[0][0]:
                return ordered[0][1], False
            if m >= ordered[-1][0]:
                return ordered[-1][1], False
            for (m0, t0), (m1, t1) in zip(ordered, ordered[1:]):
                if m0 <= m <= m1 and m1 > m0:
                    return t0 + ((m - m0) / (m1 - m0)) * (t1 - t0), False
    if dtype == "bf16" and gpu.get("bf16_tflops"):
        val = float(gpu["bf16_tflops"])
        if val > 0:
            return val, False
    # If an explicit non-default dtype or small_m_tc op has no calibrated ceiling, signal NEEDS_CALIBRATION!
    if dtype != "bf16" or str(spec.get("modality", "")) == "small_m_tc":
        return None, True
    # Only fallback for uncalibrated BF16 if user explicitly provided no GEMM table at all
    return None, True


def _spec_vram_bytes(spec: dict[str, Any]) -> tuple[float, float]:
    bytes_r = float(spec.get("vram_read_bytes", spec.get("vram_bytes_read", spec.get("bytes_read", 0.0))) or 0.0)
    bytes_w = float(spec.get("vram_write_bytes", spec.get("vram_bytes_write", spec.get("bytes_write", 0.0))) or 0.0)
    return bytes_r, bytes_w


def _normalize_op_specs(op_specs: list[dict[str, Any]] | dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Accept either a list of op dicts or a dict mapping op_name -> spec dict."""
    if isinstance(op_specs, dict):
        inner = op_specs.get("ops", op_specs)
        if isinstance(inner, dict):
            return {str(k): {**v, "name": str(k)} for k, v in inner.items() if isinstance(v, dict)}
        op_specs = inner if isinstance(inner, list) else []
    return {str(s["name"]): s for s in op_specs if isinstance(s, dict) and "name" in s}


def _compute_op_floor_ms(spec: dict[str, Any], machine: dict[str, Any]) -> tuple[float, str, str, bool]:
    """Compute `(floor_ms, modality, dominant_engine, needs_calibration)`."""
    machine = _normalize_machine_bandwidths(machine)
    gpu = machine.get("gpu", {})
    host = machine.get("host", {})
    pcie = machine.get("pcie", {})
    nvme = machine.get("nvme", {})

    in_graph = spec.get("graph", True) is not False
    if in_graph:
        default_launch_us = float(gpu.get("graph_node_overhead_us", gpu.get("launch_overhead_us", 5.0)))
    else:
        default_launch_us = float(gpu.get("launch_overhead_us", gpu.get("graph_node_overhead_us", 5.0)))
    num_launches = max(1, int(spec.get("num_launches", 1) or 1))
    launch_ms = float(spec.get("launch_overhead_ms", default_launch_us / 1000.0)) * num_launches

    bytes_r, bytes_w = _spec_vram_bytes(spec)
    tot_vram = bytes_r + bytes_w
    pcie_bytes = float(spec.get("pcie_bytes", 0.0) or 0.0)
    cpu_bytes = float(spec.get("cpu_dram_bytes", 0.0) or 0.0)
    nvme_bytes = float(spec.get("nvme_bytes", 0.0) or 0.0)
    flops = float(spec.get("flops", 0.0) or 0.0)
    declared_engine = str(spec.get("engine", "")).lower().strip()

    if spec.get("is_fusable_glue") or str(spec.get("modality", "")) == "fuse_only":
        bw = _interp_vram_bw_gbps(machine, bytes_r / tot_vram if tot_vram > 0 else 1.0)
        return _safe_div_ms(tot_vram, bw) + launch_ms, "fuse_only", "gpu_vram", False

    modality = str(spec.get("modality", "streaming"))
    is_pure_non_gpu = (
        tot_vram == 0.0
        and (cpu_bytes > 0.0 or pcie_bytes > 0.0 or nvme_bytes > 0.0 or declared_engine in ("cpu", "cpu_dram", "pcie", "nvme"))
    )

    candidates: list[tuple[float, str]] = []
    needs_cal = False

    # 1. GPU VRAM & GPU Compute candidates ONLY when op actually runs on GPU
    if not is_pure_non_gpu:
        if tot_vram > 0:
            if spec.get("l2_resident") and gpu.get("l2_read_gbps"):
                vram_bw = float(gpu["l2_read_gbps"])
            elif modality == "constrained" and spec.get("access_pattern") == "random_gather":
                vram_bw = float(gpu.get("random_gather_gbps", _interp_vram_bw_gbps(machine, 1.0) * 0.10))
            else:
                vram_bw = _interp_vram_bw_gbps(machine, bytes_r / tot_vram)
            t_vram = _safe_div_ms(tot_vram, vram_bw)
        else:
            t_vram = 0.0

        t_comp = 0.0
        if flops > 0:
            tflops, miss_cal = _lookup_gemm_tflops(gpu, spec)
            if miss_cal or tflops is None:
                needs_cal = True
            else:
                t_comp = flops / (tflops * 1e9)

        if modality == "constrained" and spec.get("max_parallelism") and gpu.get("sm_count"):
            occ_cap = min(1.0, float(spec["max_parallelism"]) / float(gpu["sm_count"]))
            if occ_cap > 0:
                t_vram /= occ_cap
                t_comp /= occ_cap

        if tot_vram > 0 or (flops == 0 and not candidates):
            candidates.append((t_vram + launch_ms, "gpu_vram"))
        if flops > 0 and not needs_cal:
            candidates.append((t_comp + launch_ms, "gpu_compute"))

    # 2. PCIe & CPU DRAM (solo bandwidth when alone; overlap bandwidth ONLY when concurrent!)
    joint_dram = (pcie_bytes > 0.0) and (cpu_bytes > 0.0)
    if pcie_bytes > 0:
        if joint_dram:
            pcie_bw = float(pcie.get("h2d_overlap_gbps", pcie.get("h2d_solo_gbps", 25.0)) or 0.0)
        else:
            pcie_bw = float(pcie.get("h2d_solo_gbps", pcie.get("h2d_overlap_gbps", 25.0)) or 0.0)
        candidates.append((_safe_div_ms(pcie_bytes, pcie_bw), "pcie"))

    if cpu_bytes > 0:
        if joint_dram:
            cpu_bw = float(host.get("cpu_overlap_gbps", host.get("dram_gbps", 80.0)) or 0.0)
        else:
            cpu_bw = float(host.get("dram_gbps", host.get("cpu_overlap_gbps", 80.0)) or 0.0)
        candidates.append((_safe_div_ms(cpu_bytes, cpu_bw), "cpu_dram"))

    if joint_dram:
        dram_total_bw = float(host.get("dram_gbps", 80.0) or 0.0)
        candidates.append((_safe_div_ms(pcie_bytes + cpu_bytes, dram_total_bw), "dram_joint"))

    # 3. NVMe (apply `random_4k` constrained regime strictly when NVMe is active & wins!)
    if nvme_bytes > 0:
        if spec.get("nvme_access") == "random_4k":
            nvme_bw = float(nvme.get("random_4k_gbps", 0.6) or 0.0)
        else:
            nvme_bw = float(nvme.get("seq_read_gbps", 5.0) or 0.0)
        candidates.append((_safe_div_ms(nvme_bytes, nvme_bw), "nvme"))

    if not candidates:
        return 0.0, modality, "gpu_compute" if needs_cal else "gpu_vram", needs_cal

    floor_ms, engine = max(candidates, key=lambda x: x[0])
    if engine == "dram_joint":
        modality = "dram_joint"
    elif engine == "nvme" and spec.get("nvme_access") == "random_4k":
        modality = "constrained"
    return floor_ms, modality, engine, needs_cal


def analyze_roofline(
    machine: dict[str, Any],
    op_specs: list[dict[str, Any]] | dict[str, Any],
    measured_ops_ms: dict[str, float],
    step_wall_ms: float | None = None,
) -> dict[str, Any]:
    """Produce unified multi-engine + 4-modal SOL & Amdahl priority table."""
    total_measured = sum(max(0.0, float(v)) for v in measured_ops_ms.values())
    denom_ms = float(step_wall_ms) if (step_wall_ms and step_wall_ms > 0) else max(total_measured, 1e-9)
    multi_engine_overlap = bool(step_wall_ms and step_wall_ms > 0 and total_measured > denom_ms * 1.01)
    sync_bubble_ms = max(0.0, denom_ms - total_measured) if step_wall_ms else 0.0
    sync_bubble_pct = (sync_bubble_ms / denom_ms) * 100.0 if denom_ms > 0 else 0.0

    spec_map = _normalize_op_specs(op_specs)
    assessments: list[OpAssessment] = []
    missing_specs: list[str] = []
    uncalibrated_ops: list[str] = []

    for name, raw_ms in measured_ops_ms.items():
        actual_ms = float(raw_ms)
        if actual_ms <= 0:
            continue
        spec = spec_map.get(name)
        if spec is None:
            missing_specs.append(name)
            continue
        floor_ms, modality, engine, needs_cal = _compute_op_floor_ms(spec, machine)
        share_pct = (actual_ms / denom_ms) * 100.0

        if needs_cal:
            uncalibrated_ops.append(name)
            assessments.append(
                OpAssessment(
                    name=name,
                    modality=modality,
                    engine=engine,
                    actual_ms=round(actual_ms, 4),
                    floor_ms=0.0,
                    sol_pct=0.0,
                    share_pct=round(share_pct, 2),
                    recoverable_e2e_pct=round(share_pct, 2),
                    verdict="NEEDS_CALIBRATION",
                    action="Run `kaze-kit calibrate` (or set `calibrated_tflops`) for this dtype/shape.",
                )
            )
            continue

        sol = (floor_ms / actual_ms) if actual_ms > 0 else 0.0
        sol_pct = sol * 100.0
        rec_pct = share_pct * max(0.0, 1.0 - min(1.0, sol))
        gap_ms = max(0.0, actual_ms - floor_ms)

        if modality == "fuse_only":
            verdict = "FUSE-ONLY"
            rec_pct = 0.0
            action = "Do not tune standalone; fuse into adjacent heavy kernel."
        else:
            close_thresh = MODAL_CLOSE_THRESHOLDS.get(modality, 0.85)
            if sol >= close_thresh:
                verdict = "CLOSED"
                action = "At modal hardware ceiling; stop tuning this op."
            elif rec_pct < MIN_OP_RECOVERABLE_PCT or (modality == "streaming" and gap_ms < MIN_FLOOR_GAP_MS and rec_pct < 3.0):
                verdict = "SKIP-AMDAHL"
                action = f"Recoverable E2E gain {rec_pct:.2f}% (gap {gap_ms:.3f} ms) small standalone; fuse or batch."
            else:
                verdict = f"OPEN:{engine.upper()}"
                if engine in ("dram_joint", "pcie", "nvme"):
                    action = "Macro Tier A: reduce host bytes / promote to RAM / rebalance offload."
                elif engine == "cpu_dram":
                    action = "Run static-audit --cpu-so, then tune SIMD / NUMA tiling."
                else:
                    action = "Run static-audit -> ncu-compare -> optimize hot stall."

        assessments.append(
            OpAssessment(
                name=name,
                modality=modality,
                engine=engine,
                actual_ms=round(actual_ms, 4),
                floor_ms=round(floor_ms, 4),
                sol_pct=round(sol_pct, 2),
                share_pct=round(share_pct, 2),
                recoverable_e2e_pct=round(rec_pct, 2),
                verdict=verdict,
                action=action,
            )
        )

    assessments.sort(key=lambda a: (a.recoverable_e2e_pct, a.share_pct), reverse=True)
    open_ops = [a for a in assessments if a.verdict.startswith("OPEN:")]
    # Include ALL non-CLOSED, non-FUSE-ONLY ops (incl. SKIP-AMDAHL) in convergence residual so
    # fast sub-ms decode steps composed of many small slow ops never falsely converge!
    non_closed_rec = sum(
        a.recoverable_e2e_pct for a in assessments if a.verdict not in ("CLOSED", "FUSE-ONLY")
    )
    total_recoverable_pct = round(min(100.0, non_closed_rec), 2)
    fusable_glue_share_pct = round(sum(a.share_pct for a in assessments if a.verdict == "FUSE-ONLY"), 2)
    top_share = max((a.share_pct for a in open_ops), default=0.0)
    solo_first = top_share > 50.0
    converged = (
        (total_recoverable_pct < STAGE_CONVERGE_RECOVERABLE_PCT)
        and (fusable_glue_share_pct < 10.0)
        and (sync_bubble_pct < 10.0)
        and not missing_specs
        and not uncalibrated_ops
    )

    if missing_specs:
        stage_verdict = "NEEDS_SPEC"
    elif uncalibrated_ops:
        stage_verdict = "NEEDS_CALIBRATION"
    elif sync_bubble_pct >= 10.0:
        stage_verdict = "SYNC_BUBBLE"
    elif converged:
        stage_verdict = "CONVERGED_PIVOT_TO_EXPLORE"
    elif not open_ops and fusable_glue_share_pct >= 10.0:
        stage_verdict = "FUSE_OPPORTUNITY"
    elif solo_first:
        stage_verdict = "SOLO_FIRST_DOMINANT_OP"
    else:
        stage_verdict = "OPEN_OPTIMIZE"

    return {
        "stage_verdict": stage_verdict,
        "converged": converged,
        "solo_first_required": solo_first,
        "multi_engine_overlap_detected": multi_engine_overlap,
        "step_wall_ms": round(denom_ms, 4),
        "sync_bubble_ms": round(sync_bubble_ms, 4),
        "sync_bubble_pct": round(sync_bubble_pct, 2),
        "total_recoverable_e2e_pct": total_recoverable_pct,
        "fusable_glue_share_pct": fusable_glue_share_pct,
        "missing_specs": sorted(missing_specs),
        "uncalibrated_ops": sorted(uncalibrated_ops),
        "ops": [a.to_dict() for a in assessments],
    }


def render_roofline_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Kaze Unified Roofline Analysis",
        "",
        f"- **Stage Verdict**: `{report['stage_verdict']}`",
        f"- **Step Wall Time**: `{report['step_wall_ms']:.4f} ms` (sync bubble `{report['sync_bubble_ms']:.4f} ms` / `{report['sync_bubble_pct']:.2f}%`)",
        f"- **Total Recoverable E2E Gain**: **`{report['total_recoverable_e2e_pct']:.2f}%`** (converge threshold `< {STAGE_CONVERGE_RECOVERABLE_PCT:.1f}%`)",
        f"- **Solo-First Required**: `{report['solo_first_required']}`",
        "",
        "| Op | Modality | Engine | Actual (ms) | Floor (ms) | %SOL | Share | Recoverable E2E | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for op in report["ops"]:
        lines.append(
            f"| `{op['name']}` | `{op['modality']}` | `{op['engine']}` | "
            f"{op['actual_ms']:.4f} | {op['floor_ms']:.4f} | {op['sol_pct']:.1f}% | "
            f"{op['share_pct']:.1f}% | **{op['recoverable_e2e_pct']:.2f}%** | `{op['verdict']}` |"
        )
    if report["missing_specs"]:
        lines += ["", f"> **NEEDS-SPEC**: Missing op_specs entries: {', '.join(report['missing_specs'])}"]
    if report.get("uncalibrated_ops"):
        lines += ["", f"> **NEEDS-CALIBRATION**: Missing GEMM ceiling for ops: {', '.join(report['uncalibrated_ops'])}"]
    return "\n".join(lines) + "\n"


def write_roofline_outputs(out_dir: Path, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roofline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "roofline.md").write_text(render_roofline_markdown(report), encoding="utf-8")
