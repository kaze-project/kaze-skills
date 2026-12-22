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
import math
from pathlib import Path
import tomllib
from typing import Any

MODAL_CLOSE_THRESHOLDS: dict[str, float] = {
    "streaming": 0.90,
    "small_m_tc": 0.85,
    "constrained": 0.85,
    "dram_joint": 0.90,
    "uma_joint": 0.90,
}

_GEMM_DTYPE_ALIASES: dict[str, str] = {
    "f16": "fp16",
    "half": "fp16",
    "fp8e4m3": "fp8",
    "fp8_e4m3": "fp8",
    "fp8e5m2": "fp8",
    "fp8_e5m2": "fp8",
    "fp4e2m1": "nvfp4",
    "fp4_e2m1": "nvfp4",
    "fp4": "nvfp4",
    "i8": "int8",
    "s8": "int8",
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
    floor_ms: float | None
    sol_pct: float | None
    share_pct: float
    recoverable_e2e_pct: float | None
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
        if "integrated" in dev:
            gpu["integrated"] = bool(dev["integrated"])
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
    return (bytes_count / (gbps * 1e6)) if (bytes_count > 0 and gbps > 0 and math.isfinite(gbps)) else 0.0


def _interp_vram_bw_gbps(machine: dict[str, Any], read_frac: float) -> float:
    gpu = machine.get("gpu", {})
    rf = max(0.0, min(1.0, read_frac))
    rw_map = gpu.get("vram_bw_by_rw_gbps")
    if isinstance(rw_map, dict) and rw_map:
        pts = sorted((float(k), float(v)) for k, v in rw_map.items() if float(v) > 0 and math.isfinite(float(v)))
        if pts:
            if rf <= pts[0][0]:
                return pts[0][1]
            if rf >= pts[-1][0]:
                return pts[-1][1]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                if x0 <= rf <= x1 and x1 > x0:
                    t = (rf - x0) / (x1 - x0)
                    return y0 + t * (y1 - y0)
    read_bw = float(gpu.get("vram_read_gbps", gpu.get("dram_read_gbps", 0.0)) or 0.0)
    write_bw = float(gpu.get("vram_write_gbps", 0.0) or 0.0)
    if (rf > 0 and read_bw <= 0) or (rf < 1 and write_bw <= 0):
        return 0.0
    return rf * read_bw + (1.0 - rf) * write_bw


def _lookup_gemm_tflops(gpu: dict[str, Any], spec: dict[str, Any]) -> tuple[float | None, bool]:
    """Select the calibrated dtype and shape before interpolating M."""
    if spec.get("calibrated_tflops") is not None:
        val = float(spec["calibrated_tflops"])
        return (val, False) if math.isfinite(val) and val > 0 else (None, True)
    gemm_sol = gpu.get("gemm_sol_tflops", {})
    raw_dtype = str(spec.get("dtype", "bf16")).lower().strip()
    dtype = _GEMM_DTYPE_ALIASES.get(raw_dtype, raw_dtype)
    pts = gemm_sol.get(dtype, {}).get("gemm", []) if isinstance(gemm_sol, dict) else []
    requested = {d: spec.get(f"gemm_{d}", spec.get(f"mma_{d}")) for d in ("n", "k")}
    pts = [p for p in pts if all(value is None or p.get(d) == value for d, value in requested.items())]
    shapes = {(p.get("n"), p.get("k")) for p in pts}
    if len(shapes) > 1:
        return None, True
    ordered = sorted(
        (float(p["m"]), float(p["tflops"])) for p in pts
        if "m" in p and "tflops" in p and 0 < float(p["tflops"]) < math.inf
    )
    m_val = spec.get("gemm_m", spec.get("mma_m"))
    if ordered:
        if m_val is None:
            return max(t for _, t in ordered), False
        m = float(m_val)
        for size, value in ordered:
            if m == size:
                return value, False
        for (m0, t0), (m1, t1) in zip(ordered, ordered[1:]):
            if m0 < m < m1:
                return t0 + ((m - m0) / (m1 - m0)) * (t1 - t0), False
    if dtype == "bf16" and m_val is None and all(v is None for v in requested.values()):
        val = float(gpu.get("bf16_tflops") or 0.0)
        if 0 < val < math.inf:
            return val, False
    # No calibrated GEMM ceiling for this dtype/shape: fail closed with NEEDS_CALIBRATION.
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
    overhead = gpu.get("graph_node_overhead_us" if in_graph else "launch_overhead_us")
    per_launch = spec.get("launch_overhead_ms")
    if per_launch is None and overhead is not None:
        per_launch = float(overhead) / 1000.0
    num_launches = max(1, int(spec.get("num_launches", 1) or 1))
    launch_ms = float(per_launch or 0.0) * num_launches

    bytes_r, bytes_w = _spec_vram_bytes(spec)
    tot_vram = bytes_r + bytes_w
    pcie_bytes = float(spec.get("pcie_bytes", 0.0) or 0.0)
    cpu_bytes = float(spec.get("cpu_dram_bytes", 0.0) or 0.0)
    nvme_bytes = float(spec.get("nvme_bytes", 0.0) or 0.0)
    nvme_write_bytes = float(spec.get("nvme_write_bytes", 0.0) or 0.0)
    flops = float(spec.get("flops", 0.0) or 0.0)
    declared_engine = str(spec.get("engine", "")).lower().strip()
    is_uma = bool(gpu.get("integrated", False))
    is_uma_fold = bool(spec.get("uma_fold", False))

    if any(not math.isfinite(v) or v < 0 for v in (bytes_r, bytes_w, pcie_bytes, cpu_bytes, nvme_bytes, nvme_write_bytes, flops)):
        raise ValueError("Operator traffic and FLOPs must be finite and nonnegative")
    modality = "fuse_only" if spec.get("is_fusable_glue") else str(spec.get("modality", "streaming"))
    is_pure_non_gpu = (
        declared_engine in ("cpu", "cpu_dram", "pcie", "nvme")
        or (
            tot_vram == 0.0
            and declared_engine not in ("gpu_vram", "gpu_compute")
            and (cpu_bytes > 0.0 or pcie_bytes > 0.0 or nvme_bytes > 0.0 or nvme_write_bytes > 0.0)
        )
    )

    candidates: list[tuple[float, str]] = []
    needs_cal = False

    def transfer_ms(count: float, bandwidth: float) -> float:
        nonlocal needs_cal
        if count > 0 and not (0 < bandwidth < math.inf):
            needs_cal = True
        return _safe_div_ms(count, bandwidth)

    # 1. GPU VRAM & GPU Compute candidates ONLY when op actually runs on GPU
    if not is_pure_non_gpu:
        if per_launch is None or not math.isfinite(launch_ms) or launch_ms < 0:
            needs_cal = True
            launch_ms = 0.0
        if tot_vram > 0:
            if spec.get("l2_resident"):
                vram_bw = float(gpu.get("l2_read_gbps") or 0.0)
            elif modality == "constrained" and spec.get("access_pattern") == "random_gather":
                vram_bw = float(gpu.get("random_gather_gbps") or 0.0)
            else:
                vram_bw = _interp_vram_bw_gbps(machine, bytes_r / tot_vram)
            t_vram = transfer_ms(tot_vram, vram_bw)
        else:
            t_vram = 0.0

        is_tc_op = (
            modality == "small_m_tc"
            or spec.get("gemm_m") is not None
            or spec.get("mma_m") is not None
            or spec.get("calibrated_tflops") is not None
            or str(spec.get("compute_unit", "")).lower().strip() == "tensor_core"
            or (tot_vram == 0.0 and flops > 0)
        )
        t_comp = 0.0
        has_t_comp = False
        if flops > 0:
            tflops, miss_cal = _lookup_gemm_tflops(gpu, spec)
            if tflops is not None and not miss_cal:
                t_comp = flops / (tflops * 1e9)
                has_t_comp = True
            elif is_tc_op:
                needs_cal = True

        if modality == "constrained" and spec.get("max_parallelism") and gpu.get("sm_count"):
            occ_cap = min(1.0, float(spec["max_parallelism"]) / float(gpu["sm_count"]))
            if occ_cap > 0:
                t_vram /= occ_cap
                t_comp /= occ_cap

        if tot_vram > 0 or (flops == 0 and not candidates):
            candidates.append((t_vram + launch_ms, "gpu_vram"))
        if has_t_comp:
            candidates.append((t_comp + launch_ms, "gpu_compute"))

    # 2. Host DRAM / PCIe / Unified Memory (UMA) contention
    if is_uma:
        # Integrated UMA SoC (e.g. unified LPDDR5X): GPU and CPU share one memory controller.
        uma_bw = float(
            gpu.get("vram_read_gbps")
            or host.get("dram_gpu_local_gbps")
            or host.get("dram_gbps")
            or 0.0
        )
        uma_copy_bytes = 0.0 if is_uma_fold else (2.0 * pcie_bytes)
        if uma_copy_bytes > 0.0:
            candidates.append((transfer_ms(uma_copy_bytes, uma_bw), "uma_copy"))
        if cpu_bytes > 0.0:
            cpu_bw = float(host.get("dram_gpu_local_gbps", host.get("dram_gbps", uma_bw)) or uma_bw)
            candidates.append((transfer_ms(cpu_bytes, cpu_bw), "cpu_dram"))
        gpu_uma_bytes = tot_vram if (not is_pure_non_gpu and not spec.get("l2_resident")) else 0.0
        active_uma_streams = sum(1 for b in (gpu_uma_bytes, cpu_bytes, uma_copy_bytes) if b > 0.0)
        if active_uma_streams >= 2:
            candidates.append((transfer_ms(gpu_uma_bytes + cpu_bytes + uma_copy_bytes, uma_bw), "uma_joint"))
    else:
        # Discrete GPU: solo bandwidth when alone; overlap + GPU-local DRAM ceiling when concurrent!
        numa_mode = str(spec.get("numa", "")).lower().strip()
        if numa_mode == "numa_tp":
            dram_ceiling_bw = float(host.get("dram_gbps", host.get("dram_gpu_local_gbps", 0.0)) or 0.0)
        else:
            dram_ceiling_bw = float(host.get("dram_gpu_local_gbps", host.get("dram_gbps", 0.0)) or 0.0)

        joint_dram = (pcie_bytes > 0.0) and (cpu_bytes > 0.0)
        if pcie_bytes > 0:
            if joint_dram:
                pcie_bw = float(pcie.get("h2d_overlap_gbps") or 0.0)
            else:
                pcie_bw = float(pcie.get("h2d_solo_gbps") or 0.0)
            candidates.append((transfer_ms(pcie_bytes, pcie_bw), "pcie"))

        if cpu_bytes > 0:
            if joint_dram:
                cpu_bw = float(host.get("cpu_overlap_gbps") or 0.0)
            else:
                cpu_bw = dram_ceiling_bw
            candidates.append((transfer_ms(cpu_bytes, cpu_bw), "cpu_dram"))

        if joint_dram:
            candidates.append((transfer_ms(pcie_bytes + cpu_bytes, dram_ceiling_bw), "dram_joint"))

    # 3. NVMe (read + optional write; apply `random_4k` constrained regime strictly when active & wins!)
    if nvme_bytes > 0 or nvme_write_bytes > 0:
        if spec.get("nvme_access") == "random_4k":
            nvme_r_bw = float(nvme.get("random_4k_gbps") or 0.0)
        else:
            nvme_r_bw = float(nvme.get("seq_read_gbps") or 0.0)
        nvme_w_bw = float(nvme.get("seq_write_gbps") or 0.0)
        t_nvme = transfer_ms(nvme_bytes, nvme_r_bw) + transfer_ms(nvme_write_bytes, nvme_w_bw)
        candidates.append((t_nvme, "nvme"))

    if not candidates:
        return 0.0, modality, "gpu_compute" if needs_cal else "gpu_vram", needs_cal

    floor_ms, engine = max(candidates, key=lambda x: x[0])
    if engine == "dram_joint":
        modality = "dram_joint"
    elif engine == "uma_joint":
        modality = "uma_joint"
    elif engine == "nvme" and spec.get("nvme_access") == "random_4k":
        modality = "constrained"
    return floor_ms, modality, engine, needs_cal


def _resolve_spec_for_measured_name(
    measured_name: str,
    spec_map: dict[str, dict[str, Any]],
    symbol_index: dict[str, str],
) -> tuple[str, dict[str, Any]] | None:
    if measured_name in spec_map:
        return measured_name, spec_map[measured_name]
    if measured_name in symbol_index:
        canonical = symbol_index[measured_name]
        return canonical, spec_map[canonical]
    # Match unmangled prefix (e.g. `void my_kernel<bf16>(...)` matching `kernel_symbols: ["my_kernel"]`).
    for sym, canonical in symbol_index.items():
        if sym and (measured_name.startswith(sym + "(") or measured_name.startswith(sym + "<") or f" {sym}(" in measured_name or f" {sym}<" in measured_name):
            return canonical, spec_map[canonical]
    return None


def duration_ms(value: Any) -> float:
    """Require a finite JSON number. Booleans are not operator timings."""
    if type(value) not in (int, float) or value < 0:
        raise ValueError("Profile durations must be finite, nonnegative numbers")
    try:
        ms = float(value)
    except OverflowError as exc:
        raise ValueError("Profile duration exceeds the numeric range") from exc
    if not math.isfinite(ms):
        raise ValueError("Profile durations must be finite, nonnegative numbers")
    return ms


def analyze_roofline(
    machine: dict[str, Any],
    op_specs: list[dict[str, Any]] | dict[str, Any],
    measured_ops_ms: dict[str, float],
    step_wall_ms: float | None = None,
    gpu_union_active_ms: float | None = None,
) -> dict[str, Any]:
    """Produce unified multi-engine + 4-modal SOL & Amdahl priority table."""
    machine_norm = _normalize_machine_bandwidths(machine)
    total_measured = duration_ms(sum(duration_ms(v) for v in measured_ops_ms.values()))
    if total_measured == 0:
        raise ValueError("Measured durations must cover at least one active operator")
    if step_wall_ms is not None:
        step_wall_ms = duration_ms(step_wall_ms)
    if gpu_union_active_ms is not None:
        gpu_union_active_ms = duration_ms(gpu_union_active_ms)
    denom_ms = float(step_wall_ms) if (step_wall_ms and step_wall_ms > 0) else max(total_measured, 1e-9)
    active_ref_ms = (
        float(gpu_union_active_ms)
        if (gpu_union_active_ms is not None and float(gpu_union_active_ms) > 0)
        else total_measured
    )
    multi_engine_overlap = bool(step_wall_ms and step_wall_ms > 0 and total_measured > denom_ms * 1.01)
    sync_bubble_ms = max(0.0, denom_ms - active_ref_ms) if step_wall_ms else 0.0
    sync_bubble_pct = (sync_bubble_ms / denom_ms) * 100.0 if denom_ms > 0 else 0.0

    spec_map = _normalize_op_specs(op_specs)
    symbol_index: dict[str, str] = {}
    for canonical, spec in spec_map.items():
        syms = spec.get("kernel_symbols")
        if isinstance(syms, list):
            for s in syms:
                if isinstance(s, str) and s.strip():
                    symbol_index.setdefault(s.strip(), canonical)
        single_k = spec.get("kernel")
        if isinstance(single_k, str) and single_k.strip():
            symbol_index.setdefault(single_k.strip(), canonical)

    # Aggregate measured durations by canonical op spec name (handling multiple kernel symbols per op).
    aggregated_ms: dict[str, float] = {}
    missing_specs: list[str] = []
    for name, raw_ms in measured_ops_ms.items():
        actual_ms = float(raw_ms)
        if actual_ms <= 0:
            continue
        resolved = _resolve_spec_for_measured_name(name, spec_map, symbol_index)
        if resolved is None:
            missing_specs.append(name)
            continue
        canonical, _ = resolved
        aggregated_ms[canonical] = aggregated_ms.get(canonical, 0.0) + actual_ms

    assessments: list[OpAssessment] = []
    uncalibrated_ops: list[str] = []
    step_gpu_uma_bytes = 0.0
    step_cpu_bytes = 0.0
    step_pcie_bytes = 0.0
    step_uma_copy_bytes = 0.0

    for name, actual_ms in aggregated_ms.items():
        spec = spec_map[name]
        floor_ms, modality, engine, needs_cal = _compute_op_floor_ms(spec, machine_norm)
        share_pct = (actual_ms / denom_ms) * 100.0

        br, bw = _spec_vram_bytes(spec)
        if not spec.get("l2_resident"):
            step_gpu_uma_bytes += br + bw
        p_b = float(spec.get("pcie_bytes", 0.0) or 0.0)
        c_b = float(spec.get("cpu_dram_bytes", 0.0) or 0.0)
        step_pcie_bytes += p_b
        step_cpu_bytes += c_b
        if not bool(spec.get("uma_fold", False)):
            step_uma_copy_bytes += 2.0 * p_b

        if needs_cal:
            uncalibrated_ops.append(name)
            assessments.append(
                OpAssessment(
                    name=name,
                    modality=modality,
                    engine=engine,
                    actual_ms=round(actual_ms, 4),
                    floor_ms=None,
                    sol_pct=None,
                    share_pct=round(share_pct, 2),
                    recoverable_e2e_pct=None,
                    verdict="NEEDS_CALIBRATION",
                    action=(
                        "Measure the active NVMe access pattern with the target scratch directory."
                        if spec.get("nvme_bytes") or spec.get("nvme_write_bytes")
                        else "Measure the missing bandwidth, launch or compute ceiling for the active hardware."
                    ),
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
                if engine in ("uma_joint", "uma_copy"):
                    action = "UMA Tier A: enable `uma_fold: true`, cut unified RAM bytes, or keep work on GPU."
                elif engine in ("dram_joint", "pcie", "nvme"):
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

    gpu_meta = machine_norm.get("gpu", {})
    host_meta = machine_norm.get("host", {})
    is_uma_host = bool(gpu_meta.get("integrated", False))
    step_uma_joint_floor_ms = 0.0
    step_dram_joint_floor_ms = 0.0
    if is_uma_host:
        uma_bw = float(
            gpu_meta.get("vram_read_gbps")
            or host_meta.get("dram_gpu_local_gbps")
            or host_meta.get("dram_gbps")
            or 0.0
        )
        step_uma_joint_floor_ms = _safe_div_ms(step_gpu_uma_bytes + step_cpu_bytes + step_uma_copy_bytes, uma_bw)
    elif step_pcie_bytes > 0.0 and step_cpu_bytes > 0.0:
        dram_local_bw = float(host_meta.get("dram_gpu_local_gbps", host_meta.get("dram_gbps", 0.0)) or 0.0)
        step_dram_joint_floor_ms = _safe_div_ms(step_pcie_bytes + step_cpu_bytes, dram_local_bw)

    assessments.sort(key=lambda a: (a.recoverable_e2e_pct is None, a.recoverable_e2e_pct or 0.0, a.share_pct), reverse=True)
    open_ops = [a for a in assessments if a.verdict.startswith("OPEN:")]
    # Include ALL non-CLOSED, non-FUSE-ONLY ops (incl. SKIP-AMDAHL) in convergence residual so
    # fast sub-ms decode steps composed of many small slow ops never falsely converge!
    non_closed_rec = sum(
        a.recoverable_e2e_pct for a in assessments if a.recoverable_e2e_pct is not None and a.verdict not in ("CLOSED", "FUSE-ONLY")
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
        "integrated_uma": is_uma_host,
        "step_wall_ms": round(denom_ms, 4),
        "step_uma_joint_floor_ms": round(step_uma_joint_floor_ms, 4),
        "step_dram_joint_floor_ms": round(step_dram_joint_floor_ms, 4),
        "sync_bubble_ms": round(sync_bubble_ms, 4),
        "sync_bubble_pct": round(sync_bubble_pct, 2),
        "total_recoverable_e2e_pct": None if uncalibrated_ops or missing_specs else total_recoverable_pct,
        "fusable_glue_share_pct": fusable_glue_share_pct,
        "missing_specs": sorted(missing_specs),
        "uncalibrated_ops": sorted(uncalibrated_ops),
        "ops": [a.to_dict() for a in assessments],
    }


def render_roofline_markdown(report: dict[str, Any]) -> str:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}%"

    lines = [
        "# Kaze Unified Roofline Analysis",
        "",
        f"- **Stage Verdict**: `{report['stage_verdict']}`",
        f"- **Step Wall Time**: `{report['step_wall_ms']:.4f} ms` (sync bubble `{report['sync_bubble_ms']:.4f} ms` / `{report['sync_bubble_pct']:.2f}%`)",
        f"- **Total Recoverable E2E Gain**: **`{pct(report['total_recoverable_e2e_pct'])}`** (converge threshold `< {STAGE_CONVERGE_RECOVERABLE_PCT:.1f}%`)",
        f"- **Solo-First Required**: `{report['solo_first_required']}`",
    ]
    if report.get("step_uma_joint_floor_ms", 0.0) > 0:
        lines.append(f"- **Step Unified UMA Floor**: `{report['step_uma_joint_floor_ms']:.4f} ms`")
    if report.get("step_dram_joint_floor_ms", 0.0) > 0:
        lines.append(f"- **Step Shared DRAM Joint Floor**: `{report['step_dram_joint_floor_ms']:.4f} ms`")
    lines += [
        "",
        "| Op | Modality | Engine | Actual (ms) | Floor (ms) | %SOL | Share | Recoverable E2E | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for op in report["ops"]:
        floor = "n/a" if op["floor_ms"] is None else f"{op['floor_ms']:.4f}"
        lines.append(
            f"| `{op['name']}` | `{op['modality']}` | `{op['engine']}` | "
            f"{op['actual_ms']:.4f} | {floor} | {pct(op['sol_pct'])} | "
            f"{op['share_pct']:.1f}% | **{pct(op['recoverable_e2e_pct'])}** | `{op['verdict']}` |"
        )
    if report["missing_specs"]:
        lines += ["", f"> **NEEDS-SPEC**: Missing op_specs entries: {', '.join(report['missing_specs'])}"]
    if report.get("uncalibrated_ops"):
        lines += ["", f"> **NEEDS-CALIBRATION**: Missing hardware ceilings for ops: {', '.join(report['uncalibrated_ops'])}"]
    return "\n".join(lines) + "\n"


def write_roofline_outputs(out_dir: Path, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roofline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "roofline.md").write_text(render_roofline_markdown(report), encoding="utf-8")
