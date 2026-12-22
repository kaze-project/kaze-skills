"""G0-G6 Fail-Fast Verification Pyramid & Fail-Closed Anti-Goodhart evaluation engine.

Anchors strictly to the unified 6-Verb JSON Agent Control Plane (`control_plane_version >= 1`).
All validators fail closed on missing required keys, boolean coercion, NaN/Inf values,
unrecognized invariant statuses, and empty or multi-JSON runtime output.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib
from typing import Any

from . import KAZE_DIR, MACHINE_FILE
from .adapters import get_adapter
from .adapters.base import RuntimeAdapter
from .lock import acquire_lease, format_gpu_spec, parse_gpu_ids, resolve_main_repo, visible_gpu_selectors

ALLOWED_INVARIANT_STATUSES = frozenset({"pass", "not_applicable"})


def _resolve_explore_baseline_kl(repo: Path) -> float | None:
    """If inside `.kaze/explore/<topic>/worktree` or `.kaze/integrate/<combo>/worktree`, read `master_baseline_kl`."""
    try:
        r = repo.resolve()
        if r.name == "worktree" and r.parent.parent.name in ("explore", "integrate"):
            st_file = r.parent / "state.json"
            if st_file.is_file():
                st = json.loads(st_file.read_text(encoding="utf-8"))
                val = _as_finite_float(st.get("master_baseline_kl"))
                if val is not None and val > 0.0:
                    return val
    except Exception:
        pass
    return None


def _hash_dir_files(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            out[p.relative_to(root).as_posix()] = h.hexdigest()
    return out


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _as_exact_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return int(val)


@dataclasses.dataclass
class GateVerdict:
    tier: str
    passed: bool
    reason: str
    duration_s: float
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "passed": self.passed,
            "reason": self.reason,
            "duration_s": round(self.duration_s, 3),
            "details": self.details,
        }


def validate_bench_compare_anti_goodhart(
    payload: dict[str, Any],
    min_gain_pct: float = 0.5,
    max_guard_regress_pct: float = 1.5,
    allow_neutral_warm: bool = False,
    is_guard: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed Anti-Goodhart checks on `<bin> bench --compare --json` output (v1 contract)."""
    if not isinstance(payload, dict) or not payload:
        return False, "invalid_bench_json", {}
    if not math.isfinite(min_gain_pct) or not math.isfinite(max_guard_regress_pct) or max_guard_regress_pct < 0.0:
        return False, "invalid_bench_thresholds", {}

    if "pass" in payload and payload["pass"] is not True:
        return False, "bench_failed", {}
    if payload.get("status") == "error" or ("mode" in payload and payload["mode"] != "abba_compare"):
        return False, "invalid_bench_report", {}
    if type(payload.get("screen_rejected", False)) is not bool:
        return False, "invalid_screen_rejected", {}
    if payload.get("screen_rejected") is True:
        return (
            False,
            "screen_rejected",
            {"delta_pct": _as_finite_float(payload.get("delta_pct")), "screen_only": True},
        )

    delta_pct = _as_finite_float(payload.get("delta_pct"))
    if delta_pct is None:
        return False, "missing_or_nonfinite_delta_pct", {}

    ref = payload.get("ref") if isinstance(payload.get("ref"), dict) else None
    cand = payload.get("cand") if isinstance(payload.get("cand"), dict) else None
    if ref is None or cand is None:
        return False, "missing_ref_or_cand_telemetry", {}

    for side, summary in (("reference", ref), ("candidate", cand)):
        dropped = summary.get("dropped")
        count = len(dropped) if isinstance(dropped, list) else _as_exact_int(dropped)
        if count != 0:
            return False, f"{side}_dropped_scenarios:{dropped}", {"ref": ref, "cand": cand}
        for field in ("weighted", "load_ms", "rss_mib", "vram_static_mib"):
            if field in summary:
                value = _as_finite_float(summary[field])
                if value is None or value < 0 or (field == "weighted" and value == 0):
                    return False, f"invalid_{side}_{field}", {}

    for label in ("context", "seqs"):
        key = f"effective_{label}"
        before, after = _as_exact_int(ref.get(key)), _as_exact_int(cand.get(key))
        if before is None or after is None or before <= 0 or after <= 0:
            return False, f"invalid_{key}_telemetry", {"ref": ref.get(key), "cand": cand.get(key)}
        if before != after:
            reason = f"candidate_clamped_{label}:{after}<{before}" if after < before else f"mismatched_{key}"
            return False, reason, {f"ref_{label}": before, f"cand_{label}": after}

    if type(payload.get("consistent_pairs")) is not bool:
        return False, "invalid_consistent_pairs", {}
    if payload.get("consistent_pairs") is False and not (allow_neutral_warm or is_guard):
        return False, "inconsistent_abba_pairs", {"delta_pct": round(delta_pct, 4)}

    metrics = {
        "delta_pct": round(delta_pct, 4),
        "ref_vram_static_mib": ref.get("vram_static_mib"),
        "cand_vram_static_mib": cand.get("vram_static_mib"),
        "ref_rss_mib": ref.get("rss_mib"),
        "cand_rss_mib": cand.get("rss_mib"),
        "ref_load_ms": ref.get("load_ms"),
        "cand_load_ms": cand.get("load_ms"),
    }

    if is_guard:
        if delta_pct < -abs(max_guard_regress_pct):
            return False, f"guard_regressed:{delta_pct:.2f}%", metrics
        return True, "guard_pass", metrics

    if allow_neutral_warm:
        if delta_pct < -abs(max_guard_regress_pct):
            return False, f"neutral_warm_regressed:{delta_pct:.2f}%", metrics
        return True, "neutral_warm_pass", metrics

    if delta_pct < min_gain_pct:
        return False, f"insufficient_gain:{delta_pct:.2f}%<{min_gain_pct:.2f}%", metrics
    return True, "abba_pass", metrics


def validate_logits_verdict(
    payload: dict[str, Any],
    kl_limit: float | None = None,
    median_kl_limit: float | None = None,
    max_regret_1: int | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed evaluation of `<bin> test logits check --json` (v1 contract)."""
    if not isinstance(payload, dict) or not payload:
        return False, "invalid_logits_json", {}
    if kl_limit is not None and (not math.isfinite(kl_limit) or kl_limit < 0.0):
        return False, "invalid_kl_threshold", {}
    if median_kl_limit is not None and (not math.isfinite(median_kl_limit) or median_kl_limit < 0.0):
        return False, "invalid_median_kl_threshold", {}
    if max_regret_1 is not None and max_regret_1 < 0:
        return False, "invalid_max_regret_1_threshold", {}

    if payload.get("pass") is not True:
        reason = str(
            payload.get("reason")
            or payload.get("error")
            or ("logits_missing_pass_true" if "pass" not in payload else "logits_failed")
        )
        details: dict[str, Any] = {"pass": payload.get("pass")}
        if isinstance(payload.get("logits"), dict):
            details["logits"] = payload["logits"]
        if payload.get("error"):
            details["error"] = payload.get("error")
        return False, reason, details

    logits = payload.get("logits")
    if not isinstance(logits, dict):
        return False, "missing_logits_object", {}

    mean_kl = _as_finite_float(logits.get("mean_kl"))
    if mean_kl is None or mean_kl < 0.0:
        return False, "missing_or_nonfinite_kl", {}

    median_kl: float | None = None
    if logits.get("median_kl") is not None:
        median_kl = _as_finite_float(logits.get("median_kl"))
        if median_kl is None or median_kl < 0.0:
            return False, "nonfinite_median_kl", {}

    max_regret: float | None = None
    if logits.get("max_regret") is not None:
        max_regret = _as_finite_float(logits.get("max_regret"))
        if max_regret is None:
            return False, "nonfinite_max_regret", {}

    flips: int | None = None
    if logits.get("flips") is not None:
        flips = _as_exact_int(logits.get("flips"))
        if flips is None or flips < 0:
            return False, "invalid_flips_count", {}

    regret_1: int | None = None
    if logits.get("regret_gt_1") is not None:
        regret_1 = _as_exact_int(logits.get("regret_gt_1"))
        if regret_1 is None or regret_1 < 0:
            return False, "invalid_regret_gt_1_count", {}

    summary = {
        "mean_kl": mean_kl,
        "median_kl": median_kl,
        "flips": flips,
        "regret_gt_1": regret_1,
        "max_regret": max_regret,
        "noise_floor": _as_finite_float(logits.get("noise_floor")),
    }

    if kl_limit is not None and mean_kl > kl_limit:
        return False, f"mean_kl_exceeded:{mean_kl:.6g}>{kl_limit:.6g}", summary
    if median_kl_limit is not None:
        if median_kl is None:
            return False, "missing_median_kl_for_threshold", summary
        if median_kl > median_kl_limit:
            return False, f"median_kl_exceeded:{median_kl:.6g}>{median_kl_limit:.6g}", summary
    if max_regret_1 is not None:
        if regret_1 is None:
            return False, "missing_regret_gt_1_for_threshold", summary
        if regret_1 > max_regret_1:
            return False, f"regret_gt_1_exceeded:{regret_1}>{max_regret_1}", summary
    return True, "logits_pass", summary


def validate_invariants_verdict(payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed evaluation of `<bin> test invariants --json` (v1 `invariants[]` contract)."""
    if not isinstance(payload, dict) or not payload:
        return False, "invalid_invariants_json", {}

    if payload.get("pass") is not True:
        return False, "invariants_missing_pass_true", {"pass": payload.get("pass")}

    items = payload.get("invariants")
    if not isinstance(items, list):
        return False, "missing_invariants_list", {}

    passed: list[str] = []
    na: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    unknown: list[str] = []

    for idx, inv in enumerate(items):
        if not isinstance(inv, dict):
            unknown.append(f"#{idx}:non_dict")
            continue
        label = str(inv.get("id") or f"#{idx}")
        status = str(inv.get("status", "")).lower().strip()
        if status == "pass":
            passed.append(label)
        elif status == "not_applicable":
            na.append(label)
        elif status == "fail":
            failed.append(label)
        elif status == "skip":
            skipped.append(label)
        else:
            unknown.append(f"{label}:{status or 'missing'}")

    summary = {
        "passed": len(passed),
        "failed": len(failed),
        "skipped": len(skipped),
        "not_applicable": len(na),
        "unknown": unknown,
    }
    if failed:
        return False, f"invariants_failed:{failed}", summary
    if unknown:
        return False, f"invariants_unrecognized_status:{unknown}", summary
    if skipped:
        return False, f"invariants_unexpected_skip:{skipped}", summary
    if not passed:
        return False, "invariants_zero_passed", summary
    return True, "invariants_pass", summary


def repo_python(repo: Path) -> str:
    rel = Path(".venv") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    cand = repo / rel
    if cand.is_file():
        return str(cand)
    main_cand = resolve_main_repo(repo) / rel
    if main_cand.is_file():
        return str(main_cand)
    return sys.executable


def _run_py(
    repo: Path, args: list[str], timeout: int = 600, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [repo_python(repo), *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def _verify_payload_ok(parsed: dict[str, Any] | None) -> bool:
    return isinstance(parsed, dict) and parsed.get("pass") is True


def _span_payload_ok(parsed: dict[str, Any] | None) -> bool:
    return isinstance(parsed, dict) and parsed.get("pass") is True


def run_g0_static(
    repo: Path,
    adapter: RuntimeAdapter,
    manifest: Path,
    kernels_dir: Path,
    check_mode: str = "dev",
    check_script: Path | None = None,
    profile: str | None = None,
    require_check_script: bool = False,
    gpu: int | str | None = None,
) -> GateVerdict:
    t0 = time.monotonic()
    chk = check_script or (repo / "scripts" / "check.py")
    if require_check_script and not chk.is_file():
        return GateVerdict("G0", False, f"missing_check_script:{chk}", time.monotonic() - t0)
    if chk.is_file():
        chk_args = [str(chk), "--mode", check_mode, "--no-verify"]
        # The edge template exposes a fixed CLI. Only core packages vary in
        # which optional flags they accept.
        edge = adapter.runtime_name == "kaze-edge"
        core_script = "" if edge else chk.read_text(encoding="utf-8", errors="replace")
        if edge or "--repo-root" in core_script:
            chk_args += ["--repo-root", str(repo.resolve())]
        if edge or ("--manifest" in core_script and manifest.is_file()):
            chk_args += ["--manifest", str(manifest.resolve())]
        if kernels_dir.is_dir() and (edge or "--kernels" in core_script):
            chk_args += ["--kernels", str(kernels_dir.resolve())]
        if profile and (edge or "--profile" in core_script):
            chk_args += ["--profile", profile]
        if edge:
            machine = resolve_main_repo(repo) / KAZE_DIR / MACHINE_FILE
            if machine.is_file():
                chk_args += ["--machine", str(machine)]
            if gpu is not None:
                chk_args += ["--gpu", format_gpu_spec(gpu)]
        proc = _run_py(repo, chk_args, timeout=300)
        if proc.returncode != 0:
            return GateVerdict(
                "G0",
                False,
                f"check_py_failed_rc_{proc.returncode}",
                time.monotonic() - t0,
                {"stderr": proc.stderr[-2000:], "stdout": proc.stdout[-2000:]},
            )

    res = adapter.run_json(adapter.cmd_verify(manifest, kernels_dir, check_abi=True, gpu=gpu), timeout=120)
    if res.returncode != 0 or not _verify_payload_ok(res.parsed):
        mismatches = (res.parsed or {}).get("abi_mismatches", [])
        reason = (
            f"verify_failed_abi_mismatches_{len(mismatches)}"
            if mismatches
            else ("verify_invalid_or_empty_json" if res.returncode == 0 and res.parsed is None else f"verify_failed_rc_{res.returncode}")
        )
        return GateVerdict(
            "G0",
            False,
            reason,
            time.monotonic() - t0,
            {"parsed": res.parsed, "stderr": res.stderr[-2000:]},
        )
    return GateVerdict("G0", True, "g0_pass", time.monotonic() - t0, {"verify": res.parsed})


def run_g1_unit(
    repo: Path,
    gpu: int | str = 0,
    cpu_only: bool = False,
    kernels_dir: Path | None = None,
) -> GateVerdict:
    """Run L0 operator unit test suite under `tests/unit/` (works with or without pytest)."""
    t0 = time.monotonic()
    unit_dir = repo / "tests" / "unit"
    if not unit_dir.is_dir():
        return GateVerdict("G1", False, "missing_tests_unit_dir", time.monotonic() - t0)

    gpu_ids = [] if cpu_only else parse_gpu_ids(gpu)
    selectors = visible_gpu_selectors(gpu_ids)
    extra_env = {"CUDA_VISIBLE_DEVICES": ",".join(selectors), "KAZE_CPU_ONLY": "1" if cpu_only else "0"}
    if kernels_dir is not None:
        if not kernels_dir.is_dir():
            return GateVerdict("G1", False, f"missing_kernels_dir:{kernels_dir}", time.monotonic() - t0)
        extra_env["KAZE_KERNELS_DIR"] = str(kernels_dir.resolve())

    def _run_direct_scripts() -> tuple[int, str, str]:
        test_files = sorted(unit_dir.glob("test_*.py"))
        if not test_files:
            return 1, "", f"No test_*.py files found under {unit_dir}"
        outs: list[str] = []
        errs: list[str] = []
        for tf in test_files:
            cmd_args = [str(tf)]
            if cpu_only and "--cpu-only" in tf.read_text(encoding="utf-8", errors="replace"):
                cmd_args.append("--cpu-only")
            proc = _run_py(repo, cmd_args, timeout=600, extra_env=extra_env)
            if proc.stdout:
                outs.append(proc.stdout)
            if proc.stderr:
                errs.append(proc.stderr)
            if proc.returncode != 0:
                return proc.returncode, "\n".join(outs), "\n".join(errs)
        return 0, "\n".join(outs), "\n".join(errs)

    def _exec() -> tuple[int, str, str]:
        has_pytest = _run_py(repo, ["-c", "import pytest"], timeout=30, extra_env=extra_env).returncode == 0
        if has_pytest:
            proc = _run_py(repo, ["-m", "pytest", "-q", str(unit_dir)], timeout=600, extra_env=extra_env)
            # pytest returns exit code 5 when standalone script tests contain no `def test_*` functions.
            if proc.returncode == 5:
                return _run_direct_scripts()
            return proc.returncode, proc.stdout, proc.stderr
        return _run_direct_scripts()

    if cpu_only:
        rc, stdout, stderr = _exec()
    else:
        with acquire_lease(repo, gpu_ids, host_bench=False):
            rc, stdout, stderr = _exec()
    ok = rc == 0
    return GateVerdict(
        "G1",
        ok,
        "g1_pass" if ok else f"unit_failed_rc_{rc}",
        time.monotonic() - t0,
        {"stdout": stdout[-2000:], "stderr": stderr[-1500:], "gpu_ids": gpu_ids, "visible_devices": selectors},
    )


def run_record_anchor(
    repo: Path,
    adapter: RuntimeAdapter,
    manifest: Path,
    kernels_dir: Path,
    weights: list[Path],
    out_dir: Path,
    gpu: int | str = 0,
    questions: Path | None = None,
    capacity: int | None = None,
    logits_buffer: str | None = None,
    steps: int | None = None,
    prompt: str | None = None,
    tokens: str | None = None,
    decode_tokens: str | None = None,
    tokenizer: Path | None = None,
    seed: int | None = None,
    meta_out: Path | None = None,
) -> GateVerdict:
    """Record frozen Golden Anchor logits under GPU lease and emit SHA-256 provenance."""
    t0 = time.monotonic()
    gpu_ids = parse_gpu_ids(gpu)
    existed_before = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    with acquire_lease(repo, gpu_ids, host_bench=False):
        cmd_kwargs: dict[str, Any] = {
            "gpu": gpu,
            "questions": questions,
            "capacity": capacity,
            "logits_buffer": logits_buffer,
        }
        for k, val in (
            ("steps", steps),
            ("prompt", prompt),
            ("tokens", tokens),
            ("decode_tokens", decode_tokens),
            ("tokenizer", tokenizer),
            ("seed", seed),
        ):
            if val is not None:
                cmd_kwargs[k] = val
        res = adapter.run_json(
            adapter.cmd_test_logits_record(
                manifest,
                kernels_dir,
                weights,
                out_dir,
                **cmd_kwargs,
            ),
            timeout=1200,
        )
        ok = res.returncode == 0 and isinstance(res.parsed, dict) and res.parsed.get("pass") is True
        if not ok and not existed_before and out_dir.is_dir() and not any(out_dir.iterdir()):
            try:
                out_dir.rmdir()
            except OSError:
                pass
        meta_written: str | None = None
        anchor_hashes: dict[str, str] = {}
        if ok:
            anchor_hashes = _hash_dir_files(out_dir)
            if meta_out is not None:
                meta_out.parent.mkdir(parents=True, exist_ok=True)
                manifest_sha = ""
                if manifest.is_file():
                    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
                meta_payload = {
                    "runtime": adapter.runtime_name,
                    "manifest": str(manifest),
                    "manifest_sha256": manifest_sha,
                    "out_dir": str(out_dir),
                    "questions": str(questions) if questions is not None else None,
                    "steps": steps,
                    "seed": seed,
                    "files": anchor_hashes,
                }
                meta_out.write_text(json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta_written = str(meta_out)
        return GateVerdict(
            "ANCHOR",
            ok,
            "anchor_recorded" if ok else (
                "anchor_record_invalid_json" if res.returncode == 0 else f"anchor_record_failed_rc_{res.returncode}"
            ),
            time.monotonic() - t0,
            {
                "out_dir": str(out_dir),
                "meta_out": meta_written,
                "file_count": len(anchor_hashes),
                "parsed": res.parsed,
                "stderr": res.stderr[-1500:],
            },
        )


def run_g2_fast_correctness(
    repo: Path,
    adapter: RuntimeAdapter,
    ref_manifest: Path | None,
    cand_manifest: Path,
    ref_kernels: Path | None,
    cand_kernels: Path,
    weights: list[Path],
    anchor_dir: Path,
    gpu: int | str = 0,
    max_prompts: int = 4,
    kl_limit: float | None = None,
    median_kl_limit: float | None = None,
    max_regret_1: int | None = None,
    rows: int | None = None,
    capacity: int | None = None,
    logits_buffer: str | None = None,
    logits_first: bool = False,
    skip_span: bool = False,
) -> GateVerdict:
    t0 = time.monotonic()
    gpu_ids = parse_gpu_ids(gpu)
    eff_kl = kl_limit if kl_limit is not None else _resolve_explore_baseline_kl(repo)
    if not skip_span and (ref_manifest is None or ref_kernels is None):
        return GateVerdict("G2", False, "missing_ref_for_span", time.monotonic() - t0)

    def _run_span() -> tuple[bool, str, dict[str, Any]]:
        assert ref_manifest is not None and ref_kernels is not None
        span = adapter.run_json(
            adapter.cmd_test_span(ref_manifest, cand_manifest, ref_kernels, cand_kernels, weights, gpu=gpu),
            timeout=600,
        )
        if span.returncode != 0 or not _span_payload_ok(span.parsed):
            if span.returncode == 2 or (isinstance(span.parsed, dict) and span.parsed.get("verdict") == "inconclusive"):
                reason = "span_diff_inconclusive"
            elif span.returncode == 0 and span.parsed is None:
                reason = "span_invalid_or_empty_json"
            else:
                reason = "span_diff_failed"
            return False, reason, {"span": span.parsed, "stderr": span.stderr[-1500:]}
        return True, "span_pass", {"span": span.parsed}

    def _run_logits() -> tuple[bool, str, dict[str, Any]]:
        if not anchor_dir.exists():
            return False, "missing_golden_anchor", {"anchor_dir": str(anchor_dir)}
        check_kwargs: dict[str, Any] = {
            "gpu": gpu,
            "max_prompts": max_prompts,
            "kl_limit": eff_kl,
            "median_kl_limit": median_kl_limit,
            "max_regret_1": max_regret_1,
        }
        if rows is not None:
            check_kwargs["rows"] = rows
        if capacity is not None:
            check_kwargs["capacity"] = capacity
        if logits_buffer:
            check_kwargs["logits_buffer"] = logits_buffer
        logits = adapter.run_json(
            adapter.cmd_test_logits_check(
                cand_manifest,
                cand_kernels,
                weights,
                anchor_dir,
                **check_kwargs,
            ),
            timeout=600,
        )
        if isinstance(logits.parsed, dict) and logits.parsed:
            ok, reason, summary = validate_logits_verdict(
                logits.parsed,
                kl_limit=eff_kl,
                median_kl_limit=median_kl_limit,
                max_regret_1=max_regret_1,
            )
            if logits.returncode != 0 and ok:
                return False, f"logits_exec_failed_rc_{logits.returncode}", {
                    "stderr": logits.stderr[-1500:],
                    "logits": summary,
                }
            return ok, reason, {"logits": summary, **({"stderr": logits.stderr[-1500:]} if not ok else {})}
        return False, f"logits_exec_failed_rc_{logits.returncode}", {
            "stderr": logits.stderr[-1500:],
            "parsed": logits.parsed,
        }

    with acquire_lease(repo, gpu_ids, host_bench=False):
        if skip_span:
            ok, reason, l_det = _run_logits()
            return GateVerdict("G2", ok, reason, time.monotonic() - t0, {"span": {"skipped": True}, **l_det})

        if logits_first:
            l_ok, l_reason, l_det = _run_logits()
            if not l_ok:
                return GateVerdict("G2", False, l_reason, time.monotonic() - t0, l_det)
            s_ok, s_reason, s_det = _run_span()
            return GateVerdict("G2", s_ok, l_reason if s_ok else s_reason, time.monotonic() - t0, {**s_det, **l_det})

        s_ok, s_reason, s_det = _run_span()
        if not s_ok:
            return GateVerdict("G2", False, s_reason, time.monotonic() - t0, s_det)
        l_ok, l_reason, l_det = _run_logits()
        return GateVerdict("G2", l_ok, l_reason, time.monotonic() - t0, {**s_det, **l_det})


def validate_edge_workload(path: Path) -> None:
    """Reject incomplete speculative scenarios before acquiring a GPU lease."""
    with path.open("rb") as f:
        scenarios = tomllib.load(f).get("scenarios")
    if not isinstance(scenarios, list) or not scenarios or not all(isinstance(s, dict) for s in scenarios):
        raise ValueError(f"{path} requires a non-empty [[scenarios]] array")
    for sc in scenarios:
        if sc.get("phase") != "spec_decode":
            continue
        label = f"{path} spec_decode scenario {sc.get('name')!r}"
        ids = sc.get("tokens")
        prompt = sc.get("prompt")
        if "tokens" in sc and not isinstance(ids, list):
            if type(ids) is not int or ids < 1 or ids != sc.get("rows", ids):
                raise ValueError(f"{label} needs positive integer tokens matching rows or a list of token IDs")
        if isinstance(ids, list):
            if prompt is not None or not ids or any(type(t) is not int or not 0 <= t <= 0xFFFFFFFF for t in ids):
                raise ValueError(f"{label} requires unsigned token IDs without a second prompt")
        elif not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{label} requires real tokens or prompt. Recompile traces with --spec-tokens")
        width = sc.get("rows", ids if type(ids) is int else None)
        context = sc.get("context", 16)
        if type(context) is not int or context <= 0:
            raise ValueError(f"{label} requires a positive context")
        if width is not None:
            if type(width) is not int or not 1 < width <= context:
                raise ValueError(f"{label} requires 1 < rows <= context")
            if isinstance(ids, list) and len(ids) < max(1, context - width):
                raise ValueError(f"{label} needs at least {max(1, context - width)} real prompt tokens")


def run_g3_g4_abba(
    repo: Path,
    adapter: RuntimeAdapter,
    ref_manifest: Path,
    cand_manifest: Path,
    ref_kernels: Path,
    cand_kernels: Path,
    serve_workload: Path,
    guard_workload: Path | None,
    weights: list[Path],
    gpu: int | str = 0,
    abba_rounds: int = 2,
    screen_first: bool = True,
    min_gain_pct: float = 0.5,
    max_guard_regress_pct: float = 1.5,
    allow_neutral_warm: bool = False,
) -> GateVerdict:
    t0 = time.monotonic()
    if not serve_workload.is_file():
        return GateVerdict("G3/G4", False, f"missing_serve_workload:{serve_workload}", time.monotonic() - t0)
    guard_workload = guard_workload or repo / "workloads" / "guard.toml"
    if not guard_workload.is_file():
        return GateVerdict("G4", False, f"missing_guard_workload:{guard_workload}", time.monotonic() - t0)

    if adapter.runtime_name == "kaze-edge":
        for stage, workload in (("G3", serve_workload), ("G4", guard_workload)):
            try:
                validate_edge_workload(workload)
            except (OSError, ValueError) as exc:
                return GateVerdict(stage, False, f"invalid_workload:{exc}", time.monotonic() - t0)

    gpu_ids = parse_gpu_ids(gpu)
    screen_thresh = -abs(max_guard_regress_pct) if allow_neutral_warm else -0.2
    with acquire_lease(repo, gpu_ids, host_bench=True):
        serve = adapter.run_json(
            adapter.cmd_bench_compare(
                ref_manifest,
                cand_manifest,
                ref_kernels,
                cand_kernels,
                serve_workload,
                weights,
                gpu=gpu,
                abba_rounds=abba_rounds,
                screen_first=screen_first,
                screen_min_delta_pct=screen_thresh,
                fail_on_dropped=True,
                watchdog_secs=1500,
            ),
            timeout=1800,
        )
        if serve.returncode != 0 and (
            not isinstance(serve.parsed, dict)
            or not serve.parsed
            or (serve.parsed.get("status") == "error" and "delta_pct" not in serve.parsed)
            or (serve.parsed.get("pass") is False and "delta_pct" not in serve.parsed and serve.parsed.get("screen_rejected") is not True)
        ):
            err_msg = serve.parsed.get("error") if isinstance(serve.parsed, dict) else None
            return GateVerdict(
                "G3/G4",
                False,
                f"serve_bench_failed_rc_{serve.returncode}" + (f":{err_msg}" if err_msg else ""),
                time.monotonic() - t0,
                {"stderr": serve.stderr[-1500:], "parsed": serve.parsed},
            )
        if isinstance(serve.parsed, dict) and serve.parsed:
            ok, reason, serve_metrics = validate_bench_compare_anti_goodhart(
                serve.parsed,
                min_gain_pct=min_gain_pct,
                max_guard_regress_pct=max_guard_regress_pct,
                allow_neutral_warm=allow_neutral_warm,
                is_guard=False,
            )
            if not ok:
                return GateVerdict(
                    "G3/G4",
                    False,
                    reason,
                    time.monotonic() - t0,
                    {"serve": serve_metrics, **({"stderr": serve.stderr[-1500:]} if serve.returncode != 0 else {})},
                )
        if serve.returncode != 0 or not isinstance(serve.parsed, dict) or not serve.parsed:
            return GateVerdict(
                "G3/G4",
                False,
                f"serve_bench_failed_rc_{serve.returncode}",
                time.monotonic() - t0,
                {"stderr": serve.stderr[-1500:], "parsed": serve.parsed},
            )

        guard = adapter.run_json(
            adapter.cmd_bench_compare(
                ref_manifest,
                cand_manifest,
                ref_kernels,
                cand_kernels,
                guard_workload,
                weights,
                gpu=gpu,
                abba_rounds=1,
                screen_first=False,
                fail_on_dropped=True,
                watchdog_secs=1500,
            ),
            timeout=1800,
        )
        if guard.returncode != 0 and (
            not isinstance(guard.parsed, dict)
            or not guard.parsed
            or (guard.parsed.get("status") == "error" and "delta_pct" not in guard.parsed)
            or (guard.parsed.get("pass") is False and "delta_pct" not in guard.parsed and guard.parsed.get("screen_rejected") is not True)
        ):
            err_msg = guard.parsed.get("error") if isinstance(guard.parsed, dict) else None
            return GateVerdict(
                "G4",
                False,
                f"guard_bench_failed_rc_{guard.returncode}" + (f":{err_msg}" if err_msg else ""),
                time.monotonic() - t0,
                {"serve": serve_metrics, "stderr": guard.stderr[-1500:], "parsed": guard.parsed},
            )
        if isinstance(guard.parsed, dict) and guard.parsed:
            g_ok, g_reason, guard_metrics = validate_bench_compare_anti_goodhart(
                guard.parsed,
                max_guard_regress_pct=max_guard_regress_pct,
                is_guard=True,
            )
            if not g_ok:
                return GateVerdict(
                    "G4",
                    False,
                    g_reason,
                    time.monotonic() - t0,
                    {
                        "serve": serve_metrics,
                        "guard": guard_metrics,
                        **({"stderr": guard.stderr[-1500:]} if guard.returncode != 0 else {}),
                    },
                )
        if guard.returncode != 0 or not isinstance(guard.parsed, dict) or not guard.parsed:
            return GateVerdict(
                "G4",
                False,
                f"guard_bench_failed_rc_{guard.returncode}",
                time.monotonic() - t0,
                {"serve": serve_metrics, "stderr": guard.stderr[-1500:], "parsed": guard.parsed},
            )
        return GateVerdict(
            "G4", True, "g4_pass", time.monotonic() - t0, {"serve": serve_metrics, "guard": guard_metrics}
        )


def run_g5_milestone(
    repo: Path,
    adapter: RuntimeAdapter,
    manifest: Path,
    kernels_dir: Path,
    weights: list[Path],
    anchor_dir: Path,
    gpu: int | str = 0,
    kl_limit: float | None = None,
) -> GateVerdict:
    t0 = time.monotonic()
    if not anchor_dir.exists():
        return GateVerdict("G5", False, "missing_golden_anchor", time.monotonic() - t0, {"anchor_dir": str(anchor_dir)})
    gpu_ids = parse_gpu_ids(gpu)
    with acquire_lease(repo, gpu_ids, host_bench=False):
        inv = adapter.run_json(
            adapter.cmd_test_invariants(manifest, kernels_dir, weights, gpu=gpu),
            timeout=600,
        )
        if isinstance(inv.parsed, dict) and inv.parsed:
            inv_ok, inv_reason, inv_sum = validate_invariants_verdict(inv.parsed)
            if not inv_ok:
                return GateVerdict(
                    "G5",
                    False,
                    inv_reason,
                    time.monotonic() - t0,
                    {"invariants": inv_sum, **({"stderr": inv.stderr[-1500:]} if inv.returncode != 0 else {})},
                )
            if inv.returncode != 0:
                return GateVerdict(
                    "G5",
                    False,
                    f"invariants_exec_failed_rc_{inv.returncode}",
                    time.monotonic() - t0,
                    {"invariants": inv_sum, "stderr": inv.stderr[-1500:]},
                )
        else:
            return GateVerdict(
                "G5",
                False,
                f"invariants_exec_failed_rc_{inv.returncode}",
                time.monotonic() - t0,
                {"stderr": inv.stderr[-1500:]},
            )

        eff_kl = kl_limit if kl_limit is not None else _resolve_explore_baseline_kl(repo)
        logits = adapter.run_json(
            adapter.cmd_test_logits_check(
                manifest, kernels_dir, weights, anchor_dir, gpu=gpu, max_prompts=None, kl_limit=eff_kl
            ),
            timeout=1200,
        )
        if isinstance(logits.parsed, dict) and logits.parsed:
            l_ok, l_reason, l_sum = validate_logits_verdict(logits.parsed, kl_limit=eff_kl)
            if logits.returncode != 0 and l_ok:
                return GateVerdict(
                    "G5",
                    False,
                    f"full_logits_exec_failed_rc_{logits.returncode}",
                    time.monotonic() - t0,
                    {"invariants": inv_sum, "logits": l_sum, "stderr": logits.stderr[-1500:]},
                )
            return GateVerdict(
                "G5",
                l_ok,
                l_reason,
                time.monotonic() - t0,
                {"invariants": inv_sum, "logits": l_sum, **({"stderr": logits.stderr[-1500:]} if not l_ok else {})},
            )
        return GateVerdict(
            "G5",
            False,
            f"full_logits_exec_failed_rc_{logits.returncode}",
            time.monotonic() - t0,
            {"invariants": inv_sum, "stderr": logits.stderr[-1500:]},
        )


def write_verdict_json(out_path: Path, verdict: GateVerdict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "ALLOWED_INVARIANT_STATUSES",
    "GateVerdict",
    "get_adapter",
    "repo_python",
    "run_g0_static",
    "run_g1_unit",
    "run_g2_fast_correctness",
    "run_g3_g4_abba",
    "run_g5_milestone",
    "run_record_anchor",
    "validate_bench_compare_anti_goodhart",
    "validate_invariants_verdict",
    "validate_logits_verdict",
    "write_verdict_json",
]
