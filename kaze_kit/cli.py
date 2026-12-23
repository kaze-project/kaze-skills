"""Unified `kaze-kit` CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

from . import ANCHOR_SUBDIR, KAZE_DIR, __version__
from .adapters import detect_runtime, get_adapter
from .calibrate import add_calibrate_args, run_calibrate
from .campaign import (
    campaign_status,
    init_campaign,
    init_explore_track,
    init_integrate_combo,
    land_next,
    prepare_lane,
    read_jsonl,
    record_attempt,
    record_explore_attempt,
    record_macro_audit,
    resume_campaign,
    set_lane_status,
    stop_campaign,
    submit_commit,
    sync_lane,
    write_handoff,
)
from .doctor import run_doctor
from .speculation import SPEC_OBJECTIVES
from .gate import (
    GateVerdict,
    run_g0_static,
    run_g1_unit,
    run_g2_fast_correctness,
    run_g3_g4_abba,
    run_g5_milestone,
    run_record_anchor,
)
from .lock import EXIT_BUSY, GpuSelectionError, parse_gpu_ids, peek_locks, resolve_main_repo, run_with_lease
from .profile import (
    audit_cpu_so_file,
    audit_ptxas_and_sass,
    compare_ncu_reports,
    load_ncu_metrics_path,
    load_ncu_source_stalls_path,
    parse_nsys_csv_summary,
    render_ncu_compare_markdown,
    summarize_nsys_rep_file,
    summarize_nsys_stats,
)
from .roofline import (
    analyze_roofline,
    duration_ms,
    load_hardware_ceilings,
    render_roofline_markdown,
    write_roofline_outputs,
)
from .trace import (
    analyze_trace_records,
    check_deliverables,
    export_web_trace,
    parse_harness_transcript,
    render_trace_markdown,
)


def _emit(data: object, as_json: bool = True) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(data)


def _resolve_repo_path(repo: Path, p: Path | None) -> Path | None:
    """Resolve a CLI path against `--repo` first, falling back to `cwd`."""
    if p is None:
        return None
    if p.is_absolute():
        return p
    cand = repo / p
    if cand.exists():
        return cand.resolve()
    if p.exists():
        return p.resolve()
    return cand.resolve()


def _req_repo_path(repo: Path, p: Path) -> Path:
    resolved = _resolve_repo_path(repo, p)
    assert resolved is not None
    return resolved


def _extract_measured_ops(meas_raw: Any) -> tuple[dict[str, float], float | None, float | None]:
    """Reject truncated rankings and summary-only exports before computing convergence."""
    if not isinstance(meas_raw, dict):
        raise ValueError("Expected a map of measured operator durations")
    legacy = "ops" not in meas_raw and "top_kernels" in meas_raw
    if legacy:
        ops = {}
        if not isinstance(meas_raw["top_kernels"], list):
            raise ValueError("Expected a list of kernel timings")
        for row in meas_raw["top_kernels"]:
            if not isinstance(row, dict) or not isinstance(row.get("kernel"), str):
                raise ValueError("Expected a named kernel timing")
            key = row["kernel"]
            ops[key] = ops.get(key, 0.0) + duration_ms(row.get("per_step_ms"))
    elif isinstance(meas_raw.get("ops"), dict):
        ops = {str(k): duration_ms(v) for k, v in meas_raw["ops"].items()}
    elif any(k in meas_raw for k in ("step_wall_ms", "gpu_kernel_ms", "top_kernels")):
        raise ValueError("Profile contains no complete operator timings")
    else:
        ops = {str(k): duration_ms(v) for k, v in meas_raw.items()}
    if legacy and "gpu_kernel_ms" not in meas_raw:
        raise ValueError("Top-K export has no coverage information. Re-run profile nsys")
    if "kernel_count" in meas_raw and (type(meas_raw["kernel_count"]) is not int or len(ops) != meas_raw["kernel_count"]):
        raise ValueError("Profile is missing kernel timings")
    if "gpu_kernel_ms" in meas_raw:
        # Historical top_kernels rows and gpu_kernel_ms were rounded to four decimals.
        tolerance = 0.00005 * (1 + (len(meas_raw["top_kernels"]) if legacy else 0))
        if not math.isclose(sum(ops.values()), duration_ms(meas_raw["gpu_kernel_ms"]), abs_tol=tolerance):
            raise ValueError("Incomplete kernel coverage. Re-run profile nsys with full operator timings")
    return ops, meas_raw.get("step_wall_ms"), meas_raw.get("gpu_union_active_ms")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kaze-kit", description="Kaze unified agent engineering CLI")
    p.add_argument("--version", action="version", version=f"kaze-kit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # detect
    sp = sub.add_parser("detect", help="Detect runtime (`kaze-core` | `kaze-edge`) and required refs")
    sp.add_argument("--repo", type=Path, default=Path("."))
    sp.add_argument("--runtime", choices=("kaze-core", "kaze-edge"), default=None)

    # doctor
    sp = sub.add_parser("doctor", help="1-second pre-flight health, contract, and UMA 2MiB check")
    sp.add_argument("--repo", type=Path, default=Path("."))
    sp.add_argument("--gpu", default="0")
    sp.add_argument("--runtime", choices=("kaze-core", "kaze-edge"), default=None)
    sp.add_argument("--skip-gpu", action="store_true")

    # lock
    sp = sub.add_parser("lock", help="Acquire canonical GPU / host-bench exclusive lock")
    sp.add_argument("--repo", type=Path, default=Path("."))
    sp.add_argument("--gpu", default="0")
    sp.add_argument("--host-bench", action="store_true")
    sp.add_argument("--peek", action="store_true")
    sp.add_argument("--wait-timeout", type=float, default=None)
    sp.add_argument("--cmd-timeout", type=float, default=None)
    sp.add_argument("--wait-idle", action="store_true")
    sp.add_argument("command", nargs=argparse.REMAINDER)

    # gate
    sp_g = sub.add_parser("gate", help="Run G0-G5 Fail-Fast verification gates and Golden Anchor recording")
    g_sub = sp_g.add_subparsers(dest="gate_cmd", required=True)

    g0 = g_sub.add_parser("g0", help="G0: scripts/check.py + offline <bin> verify")
    g0.add_argument("--repo", type=Path, default=Path("."))
    g0.add_argument("--manifest", type=Path, required=True)
    g0.add_argument("--kernels", type=Path, required=True)
    g0.add_argument("--mode", choices=("dev", "release"), default="dev")
    g0.add_argument("--profile", default=None)
    g0.add_argument("--gpu", help="Ordered logical-to-physical device mapping for edge verification")

    g1 = g_sub.add_parser("g1", help="G1: L0 unit tests under tests/unit/")
    g1.add_argument("--repo", type=Path, default=Path("."))
    g1.add_argument("--gpu", default="0")
    g1.add_argument("--cpu-only", action="store_true")
    g1.add_argument("--kernels", type=Path, help="Compiled target directory for L0 operator tests")

    ga = g_sub.add_parser("record-anchor", help="Record frozen Golden Anchor logits into .kaze/anchor/")
    ga.add_argument("--repo", type=Path, default=Path("."))
    ga.add_argument("--manifest", type=Path, required=True)
    ga.add_argument("--kernels", type=Path, required=True)
    ga.add_argument("--weights", type=Path, action="append", required=True)
    ga.add_argument("--out", type=Path, default=None)
    ga.add_argument("--meta-out", type=Path, default=None, help="Optional provenance JSON output (e.g. results/baseline/anchor.meta.json)")
    ga.add_argument("--gpu", default="0")
    ga.add_argument("--questions", type=Path, default=None)
    ga.add_argument("--capacity", type=int, default=None)
    ga.add_argument("--logits-buffer", default=None)
    ga.add_argument("--steps", type=int, default=None)
    ga.add_argument("--prompt", default=None)
    ga.add_argument("--tokens", default=None)
    ga.add_argument("--decode-tokens", default=None)
    ga.add_argument("--tokenizer", type=Path, default=None)
    ga.add_argument("--seed", type=int, default=None)

    g2 = g_sub.add_parser("g2", help="G2: test span + fast logits check against golden anchor")
    g2.add_argument("--repo", type=Path, default=Path("."))
    g2.add_argument("--ref-manifest", type=Path, default=None)
    g2.add_argument("--cand-manifest", type=Path, required=True)
    g2.add_argument("--ref-kernels", type=Path, default=None)
    g2.add_argument("--cand-kernels", type=Path, required=True)
    g2.add_argument("--weights", type=Path, action="append", required=True)
    g2.add_argument("--anchor", type=Path, default=None)
    g2.add_argument("--gpu", default="0")
    g2.add_argument("--max-prompts", type=int, default=4)
    g2.add_argument("--kl", type=float, default=None)
    g2.add_argument("--median-kl", type=float, default=None)
    g2.add_argument("--max-regret-1", type=int, default=None)
    g2.add_argument("--rows", type=int, default=None)
    g2.add_argument("--capacity", type=int, default=None)
    g2.add_argument("--logits-buffer", default=None)
    g2.add_argument("--logits-first", action="store_true", help="Run fast anchor logits check before span diff")
    g2.add_argument("--skip-span", action="store_true", help="Skip span diff (e.g. macro graph-topology refactor)")

    g4 = g_sub.add_parser("g4", help="G3/G4: single-process ABBA + guard")
    g4.add_argument("--repo", type=Path, default=Path("."))
    g4.add_argument("--ref-manifest", type=Path, required=True)
    g4.add_argument("--cand-manifest", type=Path, required=True)
    g4.add_argument("--ref-kernels", type=Path, required=True)
    g4.add_argument("--cand-kernels", type=Path, required=True)
    g4.add_argument("--serve", type=Path, default=None, help="Serve workload TOML (default: <repo>/workloads/serve.toml)")
    g4.add_argument("--guard", type=Path, help="Required guard workload (default: workloads/guard.toml)")
    g4.add_argument("--weights", type=Path, action="append", required=True)
    g4.add_argument("--gpu", default="0")
    g4.add_argument("--abba-rounds", type=int, default=2)
    g4.add_argument("--no-screen-first", action="store_true")
    g4.add_argument("--min-gain-pct", type=float, default=0.5)
    g4.add_argument("--allow-neutral-warm", action="store_true")
    g4.add_argument("--spec-objective", choices=SPEC_OBJECTIVES, default="system",
                    help="Edge only. Algorithm changes require natural speculative acceptance.")

    g5 = g_sub.add_parser("g5", help="G5: built-in L1 invariants I1-I5 + full golden anchor")
    g5.add_argument("--repo", type=Path, default=Path("."))
    g5.add_argument("--manifest", type=Path, required=True)
    g5.add_argument("--kernels", type=Path, required=True)
    g5.add_argument("--weights", type=Path, action="append", required=True)
    g5.add_argument("--anchor", type=Path, default=None)
    g5.add_argument("--gpu", default="0")
    g5.add_argument("--kl", type=float, default=None)

    # calibrate
    sp_cal = sub.add_parser(
        "calibrate",
        help="Calibrate practical 4-modal GPU ceilings (bw/gemm/microarch .cu probes -> hw_profile.json)",
    )
    add_calibrate_args(sp_cal)

    # roofline
    sp = sub.add_parser("roofline", help="Compute 4-modal multi-engine Roofline & Amdahl ranking")
    sp.add_argument("--machine", type=Path, default=None, help="Optional host/PCIe/NVMe calibration (.kaze/machine.toml)")
    sp.add_argument("--hw-profile", type=Path, default=None, help="Optional GPU 4-modal calibration (.kaze/hw_profile.json)")
    sp.add_argument("--op-specs", type=Path, required=True)
    sp.add_argument("--measured", type=Path, required=True, help="JSON mapping op_name -> ms (or {step_wall_ms, ops|top_kernels})")
    sp.add_argument("--out-dir", type=Path, default=None)
    sp.add_argument("--markdown", action="store_true")

    # profile
    sp_prof = sub.add_parser("profile", help="Standardized static-audit, nsys, ncu-compare & ncu-stalls CLIs")
    prof_sub = sp_prof.add_subparsers(dest="profile_cmd", required=True)

    sp_sa = prof_sub.add_parser("static-audit", help="Fail-closed static audit of GPU ptxas/SASS and/or CPU .so")
    sp_sa.add_argument("--ptxas-log", type=Path, default=None)
    sp_sa.add_argument("--sass", type=Path, default=None)
    sp_sa.add_argument("--forbid-sass", action="append", default=[])
    sp_sa.add_argument("--cpu-so", type=Path, default=None)
    sp_sa.add_argument("--cpu-isa", default=None,
                       help="Required SIMD tier, or scalar for the baseline without a SIMD requirement")
    sp_sa.add_argument(
        "--base-family",
        action="store_true",
        help="Audit base SIMD vector width (e.g. sve2->sve, avx512_vnni->avx512) for FP32/auto-vectorized CPU kernels",
    )
    sp_sa.add_argument("--forbid-isa", action="append", default=[])

    sp_ncu = prof_sub.add_parser("ncu-compare", help="Compare two NCU CSV/JSON/.ncu-rep exports")
    sp_ncu.add_argument("--base", type=Path, required=True)
    sp_ncu.add_argument("--cand", type=Path, required=True)
    sp_ncu.add_argument("--markdown", action="store_true")

    sp_st = prof_sub.add_parser("ncu-stalls", help="Extract top per-source-line stall hotspots from NCU source export")
    sp_st.add_argument("--source-export", type=Path, required=True)
    sp_st.add_argument("--top", type=int, default=10)

    sp_nsys = prof_sub.add_parser("nsys", help="Summarize NSYS active time vs sync bubble (JSON, CSVs, or .nsys-rep/.sqlite)")
    sp_nsys.add_argument("--stats-json", type=Path, default=None)
    sp_nsys.add_argument("--rep", type=Path, default=None, help="Path to .nsys-rep or .sqlite file")
    sp_nsys.add_argument("--kernel-csv", type=Path, default=None)
    sp_nsys.add_argument("--mem-csv", type=Path, default=None)
    sp_nsys.add_argument("--api-csv", type=Path, default=None)
    sp_nsys.add_argument("--step-wall-ms", type=float, default=0.0)
    sp_nsys.add_argument("--steps", type=int, default=1)
    sp_nsys.add_argument("--top-k", type=int, default=10, help="Number of top kernels/sync API rows to include (default: 10)")
    sp_nsys.add_argument("--nvtx-range", default=None, help="Optional NVTX range name filter when inspecting .sqlite captures")

    # campaign
    sp_camp = sub.add_parser("campaign", help="Runner-agnostic optimization campaign state & Trusted-Main land")
    camp_sub = sp_camp.add_subparsers(dest="camp_cmd", required=True)

    c_init = camp_sub.add_parser("init")
    c_init.add_argument("--repo", type=Path, default=Path("."))
    c_init.add_argument("--gpu", default="0")
    c_init.add_argument("--hours", type=float, default=8.0)
    c_init.add_argument("--profile", default=None)
    c_init.add_argument("--weights", action="append", default=[])
    c_init.add_argument("--serve-workload", default="workloads/serve.toml")
    c_init.add_argument("--guard-workload", default="workloads/guard.toml")
    c_init.add_argument("--spec-objective", choices=SPEC_OBJECTIVES, default="system",
                        help="Pin system performance or natural draft/acceptance algorithm evaluation.")
    c_init.add_argument("--run-id", default=None)
    c_init.add_argument("--runtime", choices=("kaze-core", "kaze-edge"), default=None)
    c_init.add_argument("--kl", type=float, default=None)

    c_st = camp_sub.add_parser("status")
    c_st.add_argument("--repo", type=Path, default=Path("."))
    c_st.add_argument("--no-reconcile", action="store_true")
    c_st.add_argument("--run-id", default=None)

    c_ma = camp_sub.add_parser("macro-audit")
    c_ma.add_argument("--repo", type=Path, default=Path("."))
    c_ma.add_argument("--summary", required=True)
    c_ma.add_argument("--run-id", default=None)

    c_pl = camp_sub.add_parser("prepare-lane")
    c_pl.add_argument("--repo", type=Path, default=Path("."))
    c_pl.add_argument("--lane", required=True)
    c_pl.add_argument("--engine", choices=("gpu", "cpu"), default="gpu")
    c_pl.add_argument("--own", action="append", default=[])
    c_pl.add_argument("--brief", default="", help="Optional markdown brief written into lanes/<lane>/brief.md")
    c_pl.add_argument("--top-op-share", type=float, default=0.0)
    c_pl.add_argument("--force", action="store_true")
    c_pl.add_argument("--run-id", default=None)

    c_sl = camp_sub.add_parser("sync-lane", help="Reset/fast-forward a lane clone to latest main_sha")
    c_sl.add_argument("--repo", type=Path, default=Path("."))
    c_sl.add_argument("--lane", required=True)
    c_sl.add_argument("--run-id", default=None)

    c_cl = camp_sub.add_parser("close-lane")
    c_cl.add_argument("--repo", type=Path, default=Path("."))
    c_cl.add_argument("--lane", required=True)
    c_cl.add_argument("--reason", default="modal_sol_closed")
    c_cl.add_argument("--run-id", default=None)

    c_rt = camp_sub.add_parser("retire")
    c_rt.add_argument("--repo", type=Path, default=Path("."))
    c_rt.add_argument("--lane", required=True)
    c_rt.add_argument("--reason", default="retired")
    c_rt.add_argument("--run-id", default=None)

    c_res = camp_sub.add_parser("resume", help="Resume a paused_quota or stopped campaign cleanly")
    c_res.add_argument("--repo", type=Path, default=Path("."))
    c_res.add_argument("--run-id", default=None)

    c_stop = camp_sub.add_parser("stop")
    c_stop.add_argument("--repo", type=Path, default=Path("."))
    c_stop.add_argument("--converged", action="store_true")
    c_stop.add_argument("--reason", default="")
    c_stop.add_argument("--run-id", default=None)

    c_sub = camp_sub.add_parser("submit")
    c_sub.add_argument("--repo", type=Path, default=Path("."))
    c_sub.add_argument("--lane", required=True)
    c_sub.add_argument("--sha", required=True)
    c_sub.add_argument("--summary", required=True)
    c_sub.add_argument("--allow-neutral-warm", action="store_true")
    c_sub.add_argument("--logits-first", action="store_true")
    c_sub.add_argument("--skip-span", action="store_true")
    c_sub.add_argument("--run-id", default=None)

    c_land = camp_sub.add_parser("land")
    c_land.add_argument("--repo", type=Path, default=Path("."))
    c_land.add_argument("--allow-test-edit", action="store_true")
    c_land.add_argument("--dry-run", action="store_true", help="Read-only preview (never modifies main or state.json)")
    c_land.add_argument("--bg", action="store_true")
    c_land.add_argument("--run-id", default=None)

    c_att = camp_sub.add_parser("record-attempt")
    c_att.add_argument("--repo", type=Path, default=Path("."))
    c_att.add_argument("--op", required=True)
    c_att.add_argument("--hypothesis", required=True)
    c_att.add_argument("--outcome", required=True)
    c_att.add_argument("--reason", required=True)
    c_att.add_argument("--delta-pct", type=float, default=None)
    c_att.add_argument("--sha", default=None)
    c_att.add_argument("--run-id", default=None)

    c_ho = camp_sub.add_parser("handoff")
    c_ho.add_argument("--repo", type=Path, default=Path("."))
    c_ho.add_argument("--next-plan", default="")
    c_ho.add_argument("--no-wip", action="store_true")
    c_ho.add_argument("--epoch-landed", type=int, default=None)
    c_ho.add_argument("--quota-paused", action="store_true")
    c_ho.add_argument("--run-id", default=None)

    # explore
    sp_exp = sub.add_parser("explore", help="Isolated `explore/<topic>` and `integrate/<combo>` worktree management")
    exp_sub = sp_exp.add_subparsers(dest="exp_cmd", required=True)

    e_init = exp_sub.add_parser("init", help="Create isolated `explore/<topic>` branch & worktree")
    e_init.add_argument("--repo", type=Path, default=Path("."))
    e_init.add_argument("--topic", required=True)
    e_init.add_argument("--base", default="HEAD")
    e_init.add_argument("--master-baseline-kl", type=float, default=0.0)

    e_int = exp_sub.add_parser("integrate-init", help="Create isolated `integrate/<combo>` branch & worktree")
    e_int.add_argument("--repo", type=Path, default=Path("."))
    e_int.add_argument("--combo", required=True)
    e_int.add_argument("--base", default="HEAD")
    e_int.add_argument("--master-baseline-kl", type=float, default=0.0)

    e_att = exp_sub.add_parser("record-attempt", help="Log falsification or Pareto attempt in explore/integrate ledger")
    e_att.add_argument("--repo", type=Path, default=Path("."))
    e_att.add_argument("--topic", required=True)
    e_att.add_argument("--kind", choices=("explore", "integrate"), default="explore")
    e_att.add_argument("--hypothesis", required=True)
    e_att.add_argument("--outcome", required=True)
    e_att.add_argument("--reason", required=True)
    e_att.add_argument("--delta-pct", type=float, default=None)
    e_att.add_argument("--kl", type=float, default=None)

    # trace
    sp_tr = sub.add_parser("trace", help="Agent Roofline 6-metric audit, deliverable check & web export")
    sp_tr.add_argument("--mode", choices=("bringup", "optimize", "explore", "integrate"), default="optimize")
    sp_tr.add_argument("--transcript", type=Path, action="append", default=[], help="Harness JSONL transcript (agy/claude/codex)")
    sp_tr.add_argument("--events", type=Path, default=None)
    sp_tr.add_argument("--turns-json", type=Path, default=None)
    sp_tr.add_argument("--tools-json", type=Path, default=None)
    sp_tr.add_argument("--out-dir", type=Path, default=None)
    sp_tr.add_argument("--web-export", type=Path, default=None)
    sp_tr.add_argument("--check-deliverables", type=Path, default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except GpuSelectionError as exc:
        if args.cmd == "gate":
            _emit(GateVerdict(args.gate_cmd.upper(), False, f"invalid_gpu:{exc}", 0.0).to_dict())
            return 1
        sys.stderr.write(f"Invalid GPU selection: {exc}\n")
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "detect":
        _emit(detect_runtime(args.repo, runtime_override=args.runtime).to_dict())
        return 0

    if args.cmd == "doctor":
        res = run_doctor(args.repo, gpu=args.gpu, runtime_override=args.runtime, skip_gpu=args.skip_gpu)
        _emit(res)
        return 0 if res["ok"] else 1

    if args.cmd == "lock":
        gpu_ids = parse_gpu_ids(args.gpu)
        if args.peek:
            info = peek_locks(args.repo, gpu_ids, host_bench=args.host_bench)
            _emit(info)
            return 0 if info["free"] else EXIT_BUSY
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            sys.stderr.write("kaze-kit lock requires `-- <command...>` unless `--peek` is set.\n")
            return 2
        return run_with_lease(
            args.repo,
            cmd,
            gpu_ids,
            host_bench=args.host_bench,
            wait_timeout=args.wait_timeout,
            cmd_timeout=args.cmd_timeout,
            wait_idle=args.wait_idle,
        )

    if args.cmd == "gate":
        repo_root = args.repo.resolve()
        adapter = get_adapter(repo_root)
        main_repo = resolve_main_repo(repo_root)
        if args.gate_cmd == "g0":
            v = run_g0_static(
                repo_root,
                adapter,
                _req_repo_path(repo_root, args.manifest),
                _req_repo_path(repo_root, args.kernels),
                check_mode=args.mode,
                profile=args.profile,
                gpu=args.gpu,
            )
        elif args.gate_cmd == "g1":
            v = run_g1_unit(repo_root, gpu=args.gpu, cpu_only=args.cpu_only, kernels_dir=_resolve_repo_path(repo_root, args.kernels))
        elif args.gate_cmd == "record-anchor":
            out_dir = _resolve_repo_path(repo_root, args.out) if args.out else (main_repo / KAZE_DIR / ANCHOR_SUBDIR)
            assert out_dir is not None
            v = run_record_anchor(
                repo_root,
                adapter,
                _req_repo_path(repo_root, args.manifest),
                _req_repo_path(repo_root, args.kernels),
                [_req_repo_path(repo_root, w) for w in args.weights],
                out_dir,
                gpu=args.gpu,
                questions=_resolve_repo_path(repo_root, args.questions),
                capacity=args.capacity,
                logits_buffer=args.logits_buffer,
                steps=args.steps,
                prompt=args.prompt,
                tokens=args.tokens,
                decode_tokens=args.decode_tokens,
                tokenizer=_resolve_repo_path(repo_root, args.tokenizer),
                seed=args.seed,
                meta_out=_resolve_repo_path(repo_root, args.meta_out),
            )
        elif args.gate_cmd == "g2":
            if not args.skip_span and (args.ref_manifest is None or args.ref_kernels is None):
                sys.stderr.write("kaze-kit gate g2 requires --ref-manifest and --ref-kernels unless --skip-span is set.\n")
                return 2
            anchor = _resolve_repo_path(repo_root, args.anchor) if args.anchor else (main_repo / KAZE_DIR / ANCHOR_SUBDIR)
            assert anchor is not None
            v = run_g2_fast_correctness(
                repo_root,
                adapter,
                _resolve_repo_path(repo_root, args.ref_manifest),
                _req_repo_path(repo_root, args.cand_manifest),
                _resolve_repo_path(repo_root, args.ref_kernels),
                _req_repo_path(repo_root, args.cand_kernels),
                [_req_repo_path(repo_root, w) for w in args.weights],
                anchor,
                gpu=args.gpu,
                max_prompts=args.max_prompts,
                kl_limit=args.kl,
                median_kl_limit=args.median_kl,
                max_regret_1=args.max_regret_1,
                rows=args.rows,
                capacity=args.capacity,
                logits_buffer=args.logits_buffer,
                logits_first=args.logits_first,
                skip_span=args.skip_span,
            )
        elif args.gate_cmd == "g4":
            serve_path = _resolve_repo_path(repo_root, args.serve) if args.serve else (repo_root / "workloads" / "serve.toml")
            assert serve_path is not None
            v = run_g3_g4_abba(
                repo_root,
                adapter,
                _req_repo_path(repo_root, args.ref_manifest),
                _req_repo_path(repo_root, args.cand_manifest),
                _req_repo_path(repo_root, args.ref_kernels),
                _req_repo_path(repo_root, args.cand_kernels),
                serve_path,
                _resolve_repo_path(repo_root, args.guard) if args.guard else repo_root / "workloads" / "guard.toml",
                [_req_repo_path(repo_root, w) for w in args.weights],
                gpu=args.gpu,
                abba_rounds=args.abba_rounds,
                screen_first=not args.no_screen_first,
                min_gain_pct=args.min_gain_pct,
                allow_neutral_warm=args.allow_neutral_warm,
                spec_objective=args.spec_objective,
            )
        else:
            anchor = _resolve_repo_path(repo_root, args.anchor) if args.anchor else (main_repo / KAZE_DIR / ANCHOR_SUBDIR)
            assert anchor is not None
            v = run_g5_milestone(
                repo_root,
                adapter,
                _req_repo_path(repo_root, args.manifest),
                _req_repo_path(repo_root, args.kernels),
                [_req_repo_path(repo_root, w) for w in args.weights],
                anchor,
                gpu=args.gpu,
                kl_limit=args.kl,
            )
        _emit(v.to_dict())
        return 0 if v.passed else 1

    if args.cmd == "calibrate":
        return run_calibrate(args)

    if args.cmd == "roofline":
        try:
            machine = load_hardware_ceilings(machine_path=args.machine, hw_profile_path=args.hw_profile)
            specs_raw = json.loads(args.op_specs.read_text(encoding="utf-8"))
            specs = specs_raw.get("ops", specs_raw) if isinstance(specs_raw, dict) else specs_raw
            meas_raw = json.loads(args.measured.read_text(encoding="utf-8"))
            measured_ops, step_wall, gpu_union_active = _extract_measured_ops(meas_raw)
            report = analyze_roofline(
                machine,
                specs,
                measured_ops,
                step_wall_ms=step_wall,
                gpu_union_active_ms=gpu_union_active,
            )
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            sys.stderr.write(f"Invalid Roofline input: {exc}\n")
            return 2
        if args.out_dir:
            write_roofline_outputs(args.out_dir, report)
        _emit(render_roofline_markdown(report) if args.markdown else report, as_json=not args.markdown)
        return 0

    if args.cmd == "profile":
        if args.profile_cmd == "static-audit":
            has_gpu = args.ptxas_log is not None or args.sass is not None
            has_cpu = args.cpu_so is not None
            if not has_gpu and not has_cpu:
                sys.stderr.write("kaze-kit profile static-audit requires --ptxas-log/--sass and/or --cpu-so.\n")
                return 2
            combined: dict[str, Any] = {"pass": True}
            if has_gpu:
                ptxas = args.ptxas_log.read_text(encoding="utf-8", errors="replace") if args.ptxas_log else ""
                sass = args.sass.read_text(encoding="utf-8", errors="replace") if args.sass else ""
                gpu_res = audit_ptxas_and_sass(ptxas, sass, forbidden_sass=args.forbid_sass)
                if not has_cpu:
                    _emit(gpu_res)
                    return 0 if gpu_res["pass"] else 1
                combined["gpu"] = gpu_res
                combined["pass"] = combined["pass"] and bool(gpu_res["pass"])
            if has_cpu:
                cpu_res = audit_cpu_so_file(
                    args.cpu_so,
                    expected_isa=args.cpu_isa,
                    forbidden_isa=args.forbid_isa,
                    base_family=args.base_family,
                )
                if not has_gpu:
                    _emit(cpu_res)
                    return 0 if cpu_res["pass"] else 1
                combined["cpu"] = cpu_res
                combined["pass"] = combined["pass"] and bool(cpu_res["pass"])
            _emit(combined)
            return 0 if combined["pass"] else 1
        if args.profile_cmd == "ncu-compare":
            base = load_ncu_metrics_path(args.base)
            cand = load_ncu_metrics_path(args.cand)
            diff = compare_ncu_reports(base, cand)
            _emit(render_ncu_compare_markdown(diff) if args.markdown else diff, as_json=not args.markdown)
            return 0
        if args.profile_cmd == "ncu-stalls":
            res = load_ncu_source_stalls_path(args.source_export, top_k=args.top)
            _emit(res)
            return 0
        if args.profile_cmd == "nsys":
            if args.stats_json:
                stats = json.loads(args.stats_json.read_text(encoding="utf-8"))
                _emit(summarize_nsys_stats(stats))
            elif args.rep:
                _emit(
                    summarize_nsys_rep_file(
                        args.rep,
                        step_wall_ms=args.step_wall_ms,
                        steps=args.steps,
                        top_k=args.top_k,
                        nvtx_range=args.nvtx_range,
                    )
                )
            elif args.kernel_csv or args.mem_csv or args.api_csv:
                _emit(
                    parse_nsys_csv_summary(
                        kern_csv=args.kernel_csv.read_text(encoding="utf-8", errors="replace") if args.kernel_csv else "",
                        mem_csv=args.mem_csv.read_text(encoding="utf-8", errors="replace") if args.mem_csv else "",
                        api_csv=args.api_csv.read_text(encoding="utf-8", errors="replace") if args.api_csv else "",
                        step_wall_ms=args.step_wall_ms,
                        steps=args.steps,
                        top_k=args.top_k,
                    )
                )
            else:
                sys.stderr.write("kaze-kit profile nsys requires --stats-json, --rep, or --kernel-csv/--mem-csv/--api-csv.\n")
                return 2
            return 0

    if args.cmd == "campaign":
        if args.camp_cmd == "init":
            _emit(
                init_campaign(
                    args.repo,
                    gpu=args.gpu,
                    hours=args.hours,
                    profile=args.profile,
                    weights=args.weights,
                    serve_workload=args.serve_workload,
                    guard_workload=args.guard_workload,
                    spec_objective=args.spec_objective,
                    run_id=args.run_id,
                    runtime_override=args.runtime,
                    kl_limit=args.kl,
                )
            )
            return 0
        if args.camp_cmd == "status":
            _emit(campaign_status(args.repo, reconcile=not args.no_reconcile, run_id=args.run_id))
            return 0
        if args.camp_cmd == "macro-audit":
            _emit(record_macro_audit(args.repo, args.summary, run_id=args.run_id))
            return 0
        if args.camp_cmd == "prepare-lane":
            _emit(
                prepare_lane(
                    args.repo,
                    args.lane,
                    engine=args.engine,
                    owned_files=args.own,
                    brief_text=args.brief,
                    top_op_share_pct=args.top_op_share,
                    force=args.force,
                    run_id=args.run_id,
                )
            )
            return 0
        if args.camp_cmd == "sync-lane":
            _emit(sync_lane(args.repo, args.lane, run_id=args.run_id))
            return 0
        if args.camp_cmd == "close-lane":
            _emit(set_lane_status(args.repo, args.lane, "closed", reason=args.reason, run_id=args.run_id))
            return 0
        if args.camp_cmd == "retire":
            _emit(set_lane_status(args.repo, args.lane, "retired", reason=args.reason, run_id=args.run_id))
            return 0
        if args.camp_cmd == "resume":
            _emit(resume_campaign(args.repo, run_id=args.run_id))
            return 0
        if args.camp_cmd == "stop":
            _emit(stop_campaign(args.repo, converged=args.converged, reason=args.reason, run_id=args.run_id))
            return 0
        if args.camp_cmd == "submit":
            _emit(
                submit_commit(
                    args.repo,
                    args.lane,
                    args.sha,
                    args.summary,
                    allow_neutral_warm=args.allow_neutral_warm,
                    logits_first=(True if args.logits_first else None),
                    skip_span=args.skip_span,
                    run_id=args.run_id,
                )
            )
            return 0
        if args.camp_cmd == "land":
            res = land_next(
                args.repo,
                allow_test_edit=args.allow_test_edit,
                dry_run=args.dry_run,
                background=args.bg,
                run_id=args.run_id,
            )
            _emit(res)
            ok = bool(res.get("landed") or res.get("would_land") or res.get("started_background") or res.get("reason") == "queue_empty")
            return 0 if ok else 1
        if args.camp_cmd == "record-attempt":
            _emit(
                record_attempt(
                    args.repo,
                    args.op,
                    args.hypothesis,
                    args.outcome,
                    args.reason,
                    delta_pct=args.delta_pct,
                    commit_sha=args.sha,
                    run_id=args.run_id,
                )
            )
            return 0
        if args.camp_cmd == "handoff":
            _emit(
                write_handoff(
                    args.repo,
                    next_plan=args.next_plan,
                    save_wip=not args.no_wip,
                    epoch_landed=args.epoch_landed,
                    quota_paused=args.quota_paused,
                    run_id=args.run_id,
                )
            )
            return 0

    if args.cmd == "explore":
        if args.exp_cmd == "init":
            _emit(
                init_explore_track(
                    args.repo, args.topic, base_ref=args.base, master_baseline_kl=args.master_baseline_kl
                )
            )
            return 0
        if args.exp_cmd == "integrate-init":
            _emit(
                init_integrate_combo(
                    args.repo, args.combo, base_ref=args.base, master_baseline_kl=args.master_baseline_kl
                )
            )
            return 0
        if args.exp_cmd == "record-attempt":
            _emit(
                record_explore_attempt(
                    args.repo,
                    args.topic,
                    args.hypothesis,
                    args.outcome,
                    args.reason,
                    kind=args.kind,
                    delta_pct=args.delta_pct,
                    kl_value=args.kl,
                )
            )
            return 0

    if args.cmd == "trace":
        if args.check_deliverables:
            res = check_deliverables(args.check_deliverables, args.mode)
            _emit(res)
            return 0 if res["pass"] else 1
        events = read_jsonl(args.events) if args.events else []
        turns: list[dict] = json.loads(args.turns_json.read_text(encoding="utf-8")) if args.turns_json else []
        tools: list[dict] = json.loads(args.tools_json.read_text(encoding="utf-8")) if args.tools_json else []
        for tr_path in args.transcript:
            t_turns, t_tools = parse_harness_transcript(tr_path)
            turns.extend(t_turns)
            tools.extend(t_tools)
        summary = analyze_trace_records(turns, tools, events, mode=args.mode)
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "trace.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (args.out_dir / "trace.md").write_text(render_trace_markdown(summary), encoding="utf-8")
        if args.web_export:
            web = export_web_trace(summary, events)
            args.web_export.parent.mkdir(parents=True, exist_ok=True)
            args.web_export.write_text(json.dumps(web, indent=2) + "\n", encoding="utf-8")
        _emit(summary)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
