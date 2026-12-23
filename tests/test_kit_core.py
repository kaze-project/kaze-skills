"""Pure-CPU offline unit & regression tests covering all `kaze-kit` modules end-to-end."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kaze_kit.adapters import detect_runtime, get_adapter  # noqa: E402
from kaze_kit.adapters.base import CommandResult, RuntimeAdapter  # noqa: E402
from kaze_kit.calibrate import (  # noqa: E402
    MICROBENCH_DIR,
    _is_nvfp4_csv_row,
    build_rw_map,
    merge_gemm_sol,
    parse_nccl_stdout,
)
from kaze_kit.campaign import (  # noqa: E402
    _build_and_gen_bundle,
    _check_kernels_toml_integrity,
    campaign_status,
    init_campaign,
    init_explore_track,
    init_integrate_combo,
    land_next,
    prepare_lane,
    recommended_max_gpu_lanes,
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
from kaze_kit.cli import _extract_measured_ops, _resolve_repo_path, main as cli_main  # noqa: E402
from kaze_kit.doctor import run_doctor  # noqa: E402
from kaze_kit.gate import (  # noqa: E402
    run_g0_static,
    validate_edge_workload,
    run_g1_unit,
    run_g2_fast_correctness,
    run_g3_g4_abba,
    run_g5_milestone,
    run_record_anchor,
    validate_bench_compare_anti_goodhart,
    validate_invariants_verdict,
    validate_logits_verdict,
)
from kaze_kit.lock import (  # noqa: E402
    EXIT_BUSY,
    acquire_lease,
    format_gpu_spec,
    parse_buddyinfo_2mib_mib,
    parse_gpu_ids,
    peek_locks,
    run_with_lease,
    visible_gpu_selectors,
)
from kaze_kit.profile import (  # noqa: E402
    _query_sqlite_union_active_ns,
    audit_cpu_so_text,
    audit_ptxas_and_sass,
    compare_ncu_reports,
    extract_line_stalls,
    parse_ncu_metrics,
    parse_nsys_csv_summary,
    summarize_nsys_rep_file,
    summarize_nsys_stats,
)
from kaze_kit.roofline import analyze_roofline, load_hardware_ceilings, render_roofline_markdown  # noqa: E402
from kaze_kit.trace import (  # noqa: E402
    analyze_trace_records,
    check_deliverables,
    export_web_trace,
    parse_harness_transcript,
    render_trace_markdown,
)


class _OfflineDeviceCase(unittest.TestCase):
    def setUp(self) -> None:
        # Locking tests use ordinal names across subprocesses without opening a CUDA device.
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}))


class TestAdaptersAndDoctor(_OfflineDeviceCase):
    def test_doctor_skips_device_locks_on_cpu_only_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            repo = Path(td)
            (repo / "model.toml").write_text('[model]\nruntime = "kaze-core"\n', encoding="utf-8")
            info = run_doctor(repo, skip_gpu=True)
            self.assertTrue(info["gpu"]["skipped"])
            self.assertFalse(any(Path(lock).name.startswith("gpu") for lock in info["locks"]))
            with self.assertRaises(ValueError):
                with acquire_lease(repo, [0]):
                    self.fail("no visible GPU can be leased")

    def test_unavailable_gpu_has_a_machine_readable_gate_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "model.toml").write_text('[model]\nruntime = "kaze-edge"\n', encoding="utf-8")
            (repo / "tests" / "unit").mkdir(parents=True)
            for cmd in (["gate", "g1"], ["lock", "--peek"]):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "kaze_kit", *cmd, "--repo", td, "--gpu", "0"],
                    cwd=REPO_ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, text=True,
                    capture_output=True, check=False, timeout=10,
                )
                self.assertNotIn("Traceback", result.stderr)
                if cmd[0] == "gate":
                    self.assertEqual(result.returncode, 1)
                    item = json.loads(result.stdout)
                    self.assertFalse(item["passed"])
                    self.assertTrue(item["reason"].startswith("invalid_gpu:"))
                else:
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("Invalid GPU selection", result.stderr)

    def test_detect_runtime_from_model_toml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "model.toml").write_text('[model]\nname = "m"\nruntime = "kaze-edge"\n', encoding="utf-8")
            det = detect_runtime(p)
            self.assertEqual(det.runtime, "kaze-edge")
            self.assertEqual(det.schema_version, "edge-1")
            self.assertIn("references/kaze_edge_schema_v1.md", det.required_refs["kaze-bringup"])
            self.assertIn("references/cpu_cabi.md", det.required_refs["kaze-bringup"])

            (p / "model.toml").write_text('[model]\nname = "m"\nruntime = "kaze-core"\n', encoding="utf-8")
            det2 = detect_runtime(p)
            self.assertEqual(det2.runtime, "kaze-core")
            self.assertEqual(det2.schema_version, "7")
            self.assertIn("references/kaze_core_schema_v7.md", det2.required_refs["kaze-bringup"])

            (p / "model.toml").write_text('runtime = "kaze-edge"\n[model]\nname = "m"\n', encoding="utf-8")
            det3 = detect_runtime(p)
            self.assertEqual(det3.runtime, "kaze-edge")

    def test_v1_control_plane_commands_and_json_injection(self) -> None:
        # parse_json_output must reject multi-JSON stdout injection
        self.assertIsNone(RuntimeAdapter.parse_json_output('{"pass": false, "delta_pct": -50}\n{"pass": true, "delta_pct": 99}\n'))
        self.assertEqual(RuntimeAdapter.parse_json_output('[INFO] warmup done\n{"pass": true, "delta_pct": 4.2}\n'), {"pass": True, "delta_pct": 4.2})
        self.assertIsNone(RuntimeAdapter.parse_json_output("plain text no json"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1) kaze-core anchored strictly to unified 6-Verb v1 Control Plane
            (p / "model.toml").write_text('[model]\nruntime = "kaze-core"\n', encoding="utf-8")
            core = get_adapter(p)
            self.assertIn("contract", core.cmd_contract())
            c_wl = core.cmd_workload_from_trace(p / "m.json", p / "traces", p / "workloads" / "serve.toml")
            for tok in ("workload", "--manifest", "--trace", "--out", "--json"):
                self.assertIn(tok, c_wl)
            self.assertIn("--check-abi", core.cmd_verify(p / "m.json", p / "k"))
            self.assertIn("--json", core.cmd_test_logits_record(p / "m.json", p / "k", [p / "w"], p / "anc"))
            c_logits = core.cmd_test_logits_check(p / "m.json", p / "k", [p / "w"], p / "anc", max_prompts=4, kl_limit=0.005, median_kl_limit=1e-4, max_regret_1=0)
            for flag in ("--ref", "--max-prompts", "--kl", "--median-kl", "--max-regret-1", "--json"):
                self.assertIn(flag, c_logits)
            c_bench = core.cmd_bench_compare(
                p / "a.json", p / "b.json", p / "ka", p / "kb", p / "serve.toml", [p / "w"], gpu="0,1", screen_first=True
            )
            for flag in ("--screen-first", "--fail-on-dropped", "--json"):
                self.assertIn(flag, c_bench)
            self.assertIn("0,1", c_bench)

            # 2) kaze-edge anchored strictly to unified 6-Verb v1 + --machine & --draft-weights
            (p / "model.toml").write_text('[model]\nruntime = "kaze-edge"\n', encoding="utf-8")
            (p / ".kaze").mkdir(exist_ok=True)
            (p / ".kaze" / "machine.toml").write_text('[gpu]\nsm = "sm_89"\n', encoding="utf-8")
            edge = get_adapter(p)
            e_wl = edge.cmd_workload_from_trace(p / "m.json", p / "traces", p / "workloads" / "serve.toml")
            for tok in ("workload", "--manifest", "--trace", "--out", "--json"):
                self.assertIn(tok, e_wl)
            bound = edge.cmd_workload_from_trace(p / "m.json", p / "traces", p / "serve.toml",
                                                  spec_tokens=p / "ids.json", gpu="1,0")
            self.assertEqual(bound[bound.index("--spec-tokens") + 1], str(p / "ids.json"))
            self.assertEqual(bound[bound.index("--gpu") + 1], "1,0")
            self.assertIn("--check-abi", edge.cmd_verify(p / "m.json", p / "k"))
            self.assertNotIn("--check-abi", edge.cmd_verify(p / "m.json", None))
            verify_gpu = edge.cmd_verify(p / "m.json", p / "k", gpu="1,0")
            self.assertEqual(verify_gpu[verify_gpu.index("--gpu") + 1], "1,0")
            self.assertNotIn("--gpu", core.cmd_verify(p / "m.json", p / "k", gpu="1,0"))
            with self.assertRaises(ValueError):
                edge._weight_args([p / "w1", p / "w2", p / "w3"])
            e_multi_gpu = edge.cmd_bench_compare(
                p / "a.json", p / "b.json", p / "ka", p / "kb", p / "serve.toml", [p / "w1"], gpu="1,0"
            )
            self.assertEqual(e_multi_gpu[e_multi_gpu.index("--gpu") + 1], "1,0")
            e_rec = edge.cmd_test_logits_record(p / "m.json", p / "k", [p / "w1", p / "w2"], p / "anc")
            self.assertIn("--json", e_rec)
            self.assertIn("--draft-weights", e_rec)
            self.assertIn("--machine", e_rec)
            e_chk = edge.cmd_test_logits_check(p / "m.json", p / "k", [p / "w1", p / "w2"], p / "anc", max_prompts=4, kl_limit=0.01)
            for flag in ("--ref", "--max-prompts", "--kl", "--draft-weights", "--machine", "--json"):
                self.assertIn(flag, e_chk)
            e_bench = edge.cmd_bench_compare(
                p / "a.json", p / "b.json", p / "ka", p / "kb", p / "serve.toml", [p / "w1"], screen_first=True
            )
            for flag in ("--screen-first", "--fail-on-dropped", "--json", "--machine"):
                self.assertIn(flag, e_bench)

    def test_doctor_precreates_locks_resolves_worktree_and_flags_vendor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(p), check=True)
            subprocess.run(["git", "config", "user.email", "t@kaze.local"], cwd=str(p), check=True)
            subprocess.run(["git", "config", "user.name", "Kaze"], cwd=str(p), check=True)
            (p / "model.toml").write_text('[model]\nruntime = "kaze-core"\n', encoding="utf-8")
            (p / ".gitignore").write_text(".kaze/\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(p), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(p), check=True)
            (p / "prebuilt").mkdir()
            (p / ".kaze" / "anchor").mkdir(parents=True)
            (p / ".kaze" / "hw_profile.json").write_text("{}", encoding="utf-8")

            # Empty .kaze/anchor/ directory must NOT report anchor_exists=True
            res_empty_anc = run_doctor(p, gpu="0", skip_gpu=True)
            self.assertFalse(res_empty_anc["anchor_exists"])

            (p / ".kaze" / "anchor" / "recording.json").write_text("{}", encoding="utf-8")
            res = run_doctor(p, gpu="0", skip_gpu=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["anchor_exists"])
            self.assertIn("host", res)
            self.assertTrue((p / ".kaze" / "locks" / "gpu0.lock").is_file())
            self.assertTrue(any("Zero-Vendor" in w for w in res["warnings"]))

            # Inside an explore worktree, doctor MUST resolve .kaze/anchor & hw_profile from main repo
            exp = init_explore_track(p, "wt-check", master_baseline_kl=0.001)
            wt_res = run_doctor(Path(exp["worktree"]), gpu="0", skip_gpu=True)
            self.assertTrue(wt_res["ok"])
            self.assertTrue(wt_res["anchor_exists"])
            self.assertIsNotNone(wt_res["hw_profile_json"])

    def test_probe_cpu_isa_x86_64_strict_flags(self) -> None:
        from kaze_kit.doctor import _probe_cpu_isa

        with tempfile.TemporaryDirectory() as td:
            cpuinfo = Path(td) / "cpuinfo"
            real_path = Path

            def _fake_path(arg: str | Path) -> Path:
                if str(arg) == "/proc/cpuinfo":
                    return cpuinfo
                return real_path(arg)

            cases = [
                # Missing fma & f16c -> must NOT report avx512 (prevents SIGILL with -mfma -mf16c)
                ("avx512f avx512bw avx512vl avx512dq", "scalar"),
                # Missing avx512_vnni -> must NOT report avx512_bf16 (prevents SIGILL with -mavx512vnni)
                ("avx512f avx512bw avx512vl avx512dq fma f16c avx512_bf16", "avx512"),
                # Missing avx512_vnni/avx512_bf16 -> must NOT report amx
                ("avx512f avx512bw avx512vl avx512dq fma f16c amx_tile amx_bf16 amx_int8", "avx512"),
                ("avx512f avx512bw avx512vl avx512dq fma f16c", "avx512"),
                ("avx512f avx512bw avx512vl avx512dq fma f16c avx512_vnni", "avx512_vnni"),
                ("avx512f avx512bw avx512vl avx512dq fma f16c avx512_vnni avx512_bf16", "avx512_bf16"),
                ("avx512f avx512bw avx512vl avx512dq fma f16c avx512_vnni avx512_bf16 amx_tile amx_bf16 amx_int8", "amx"),
                ("avx2 fma f16c", "avx2"),
                ("avx2 fma f16c avx_vnni", "avx_vnni"),
            ]
            with patch("kaze_kit.doctor.platform.machine", return_value="x86_64"), patch(
                "kaze_kit.doctor.Path", side_effect=_fake_path
            ):
                for flags_str, expected_tier in cases:
                    cpuinfo.write_text(f"processor\t: 0\nflags\t\t: {flags_str}\n", encoding="utf-8")
                    tier, _ = _probe_cpu_isa()
                    self.assertEqual(tier, expected_tier, f"flags={flags_str!r} -> got {tier}, expected {expected_tier}")


class TestLockAndCrossProcessMutualExclusion(_OfflineDeviceCase):
    def test_visible_devices_keep_order_and_stop_at_the_first_invalid_selector(self) -> None:
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abcd,2,-1,3"}):
            self.assertEqual(visible_gpu_selectors([1, 0]), ["2", "GPU-abcd"])
            with self.assertRaises(ValueError):
                visible_gpu_selectors([3])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,02"}), self.assertRaises(ValueError):
            visible_gpu_selectors([0, 1])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(visible_gpu_selectors([]), [])
            with self.assertRaises(ValueError):
                visible_gpu_selectors([0])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,4"}), patch(
            "kaze_kit.calibrate.query_nvidia_smi", side_effect=RuntimeError("probe reached"),
        ) as query:
            with self.assertRaisesRegex(RuntimeError, "probe reached"):
                cli_main(["calibrate", "--gpu", "1", "--out", "unused"])
            query.assert_called_once_with("4")

    def test_gpu_ids_reentrant_and_order_inversion_guard(self) -> None:
        self.assertEqual(parse_gpu_ids("2,0"), [2, 0])
        self.assertEqual(format_gpu_spec([2, 0]), "2,0")
        for spec in ["2,0,2", "0,,1", "1,", "-1", "0_0", 2**32, [], [False], [2, 2]]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_gpu_ids(spec)
        # Reentrancy needs an initially free lock, even while a live GPU gate holds its lease.
        with tempfile.TemporaryDirectory() as td, patch("kaze_kit.lock._host_lock_dir", return_value=Path(td) / "host"):
            p = Path(td)
            self.assertTrue(peek_locks(p, [0], host_bench=True)["free"])
            with acquire_lease(p, [0], host_bench=True):
                with acquire_lease(p, [0], host_bench=True):
                    pass
            # Out-of-order lock upgrade ([1] -> [0, 1]) must fail closed (anti-AB-BA)
            with acquire_lease(p, [1]):
                with self.assertRaises(RuntimeError):
                    with acquire_lease(p, [0, 1]):
                        pass

    def test_real_cross_process_exclusion_no_env_spoof_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ready = p / "lock_ready"
            release = p / "lock_release"
            holder_code = (
                "import pathlib, sys, time\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from kaze_kit.lock import acquire_lease\n"
                f"repo = pathlib.Path({str(p)!r})\n"
                "with acquire_lease(repo, [0]):\n"
                f"    pathlib.Path({str(ready)!r}).write_text('1')\n"
                "    t0 = time.monotonic()\n"
                f"    while not pathlib.Path({str(release)!r}).exists() and time.monotonic() - t0 < 15.0:\n"
                "        time.sleep(0.05)\n"
            )
            holder = subprocess.Popen([sys.executable, "-B", "-c", holder_code])
            try:
                t0 = time.monotonic()
                while not ready.exists() and time.monotonic() - t0 < 10.0:
                    time.sleep(0.05)
                self.assertTrue(ready.exists(), "Holder failed to acquire cross-process lock")

                # Second process with --wait 0 MUST fail immediately with EXIT_BUSY (75), EVEN with spoofed pid=1 env var!
                env = os.environ.copy()
                env["PYTHONPATH"] = str(REPO_ROOT)
                env["KAZE_KIT_GPU_LEASE"] = f"{p.resolve()}::0::pid=1"
                rc = subprocess.run(
                    [sys.executable, "-B", "-m", "kaze_kit.cli", "lock", "--repo", str(p), "--gpu", "0", "--wait-timeout", "0", "--", sys.executable, "-c", "print('should_not_run')"],
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                self.assertEqual(rc.returncode, EXIT_BUSY, f"Expected EXIT_BUSY=75, got {rc.returncode}: {rc.stdout} {rc.stderr}")
                self.assertNotIn("should_not_run", rc.stdout)
            finally:
                release.write_text("1", encoding="utf-8")
                holder.wait(timeout=10)

            # cmd_timeout must terminate hung child and return 124
            rc_to = run_with_lease(
                p,
                [sys.executable, "-c", "import time; time.sleep(10)"],
                [0],
                cmd_timeout=0.4,
            )
            self.assertEqual(rc_to, 124)

            # wait_idle MUST fail closed on nvidia-smi error
            with patch("kaze_kit.lock.query_gpu_processes", return_value={"ok": False, "error": "nvidia-smi missing", "processes": []}):
                rc_err = run_with_lease(p, [sys.executable, "-c", "print('ok')"], [0], wait_timeout=None, wait_idle=True)
                self.assertEqual(rc_err, EXIT_BUSY)

    def test_nested_lease_no_deadlock_wait_idle_and_thread_exclusion(self) -> None:
        from kaze_kit.lock import PARENT_LEASE_ENV, strip_lease_env

        # 1) strip_lease_env removes all lease vars including KAZE_KIT_PARENT_LEASE
        cleaned = strip_lease_env({
            "KEEP": "1",
            "KAZE_KIT_GPU_LEASE": "x",
            "KAZE_KIT_HOST_BENCH_LEASE": "y",
            PARENT_LEASE_ENV: '{"pid":1}',
        })
        self.assertEqual(cleaned, {"KEEP": "1"})

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)

            # 2) Nested `kaze-kit lock --gpu 0 -- python3 ... acquire_lease(repo, [0], host_bench=True)` MUST NOT deadlock
            #    AND MUST still acquire uncovered `host_bench.lock`!
            child_code = (
                "import pathlib, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from kaze_kit.lock import acquire_lease, peek_locks\n"
                f"repo = pathlib.Path({str(p)!r})\n"
                "assert peek_locks(repo, [], host_bench=True)['free'], 'host_bench should start free'\n"
                "with acquire_lease(repo, [0], wait_timeout=0.0):\n"
                "    with acquire_lease(repo, [0], host_bench=True, wait_timeout=0.0):\n"
                "        assert not peek_locks(repo, [], host_bench=True)['free'], 'child must acquire host_bench'\n"
                "assert peek_locks(repo, [], host_bench=True)['free'], 'host_bench must release cleanly'\n"
                "print('nested_ok')\n"
            )
            res = subprocess.run(
                [sys.executable, "-B", "-m", "kaze_kit.cli", "lock", "--repo", str(p), "--gpu", "0", "--", sys.executable, "-B", "-c", child_code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("nested_ok", res.stdout)
            # Private nonce lease file must be unlinked after lock exits
            self.assertEqual(list((p / ".kaze" / "locks").glob(".lease_*.json")), [])

            # Multi-hop descendant (lock -> sh -> python) also verified via /proc ancestor walk
            sh_cmd = f"{sys.executable} -B -c \"import pathlib, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); from kaze_kit.lock import acquire_lease; \nwith acquire_lease(pathlib.Path({str(p)!r}), [0], wait_timeout=0.0): print('grandchild_ok')\""
            res_gc = subprocess.run(
                [sys.executable, "-B", "-m", "kaze_kit.cli", "lock", "--repo", str(p), "--gpu", "0", "--", "sh", "-c", sh_cmd],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(res_gc.returncode, 0, res_gc.stdout + res_gc.stderr)
            self.assertIn("grandchild_ok", res_gc.stdout)

            # Lock-order inversion in child (parent holds GPU 1, child requests [0, 1]) MUST fail closed
            inv_code = (
                "import pathlib, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from kaze_kit.lock import acquire_lease\n"
                f"repo = pathlib.Path({str(p)!r})\n"
                "try:\n"
                "    with acquire_lease(repo, [0, 1], wait_timeout=0.0):\n"
                "        sys.exit(1)\n"
                "except RuntimeError as exc:\n"
                "    assert 'Lock order inversion' in str(exc)\n"
                "    print('inversion_caught')\n"
            )
            res_inv = subprocess.run(
                [sys.executable, "-B", "-m", "kaze_kit.cli", "lock", "--repo", str(p), "--gpu", "1", "--", sys.executable, "-B", "-c", inv_code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(res_inv.returncode, 0, res_inv.stdout + res_inv.stderr)
            self.assertIn("inversion_caught", res_inv.stdout)

            # 3) Spoofed KAZE_KIT_PARENT_LEASE env var MUST STILL fail closed with EXIT_BUSY (75)
            ready = p / "sp_ready"
            release = p / "sp_release"
            holder_code = (
                "import pathlib, sys, time\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from kaze_kit.lock import acquire_lease\n"
                f"repo = pathlib.Path({str(p)!r})\n"
                "with acquire_lease(repo, [0]):\n"
                f"    pathlib.Path({str(ready)!r}).write_text('1')\n"
                "    t0 = time.monotonic()\n"
                f"    while not pathlib.Path({str(release)!r}).exists() and time.monotonic() - t0 < 15.0:\n"
                "        time.sleep(0.05)\n"
            )
            holder = subprocess.Popen([sys.executable, "-B", "-c", holder_code])
            try:
                t0 = time.monotonic()
                while not ready.exists() and time.monotonic() - t0 < 10.0:
                    time.sleep(0.05)
                self.assertTrue(ready.exists())
                spoof_env = env.copy()
                spoof_env[PARENT_LEASE_ENV] = json.dumps({
                    "pid": holder.pid,
                    "nonce": "forged_nonce",
                    "locks": [str(p / ".kaze" / "locks" / "gpu0.lock"), "/tmp/kaze-gpu0.lock"],
                })
                rc_sp = subprocess.run(
                    [sys.executable, "-B", "-m", "kaze_kit.cli", "lock", "--repo", str(p), "--gpu", "0", "--wait-timeout", "0", "--", sys.executable, "-c", "print('bad')"],
                    env=spoof_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                )
                self.assertEqual(rc_sp.returncode, EXIT_BUSY, rc_sp.stdout + rc_sp.stderr)
                self.assertNotIn("bad", rc_sp.stdout)
            finally:
                release.write_text("1", encoding="utf-8")
                holder.wait(timeout=10)

            # 4) --wait-idle with wait_timeout=None MUST wait until busy GPU process clears
            calls = [
                {"ok": True, "gpu_ids": [0], "processes": [{"pid": "9999", "name": "busy"}]},
                {"ok": True, "gpu_ids": [0], "processes": [{"pid": "9999", "name": "busy"}]},
                {"ok": True, "gpu_ids": [0], "processes": []},
            ]
            with patch("kaze_kit.lock._WAIT_IDLE_POLL_S", 0.01), patch(
                "kaze_kit.lock.query_gpu_processes", side_effect=calls
            ):
                rc_idle = run_with_lease(p, [sys.executable, "-c", "print('ran')"], [0], wait_timeout=None, wait_idle=True)
                self.assertEqual(rc_idle, 0)
            with patch("kaze_kit.lock._WAIT_IDLE_POLL_S", 0.01), patch(
                "kaze_kit.lock.query_gpu_processes",
                return_value={"ok": True, "gpu_ids": [0], "processes": [{"pid": "9999", "name": "busy"}]},
            ):
                rc_busy = run_with_lease(p, [sys.executable, "-c", "print('ran')"], [0], wait_timeout=0.0, wait_idle=True)
                self.assertEqual(rc_busy, EXIT_BUSY)

            # 5) Two threads in the SAME process MUST NOT simultaneously enter acquire_lease
            t1_entered = threading.Event()
            t1_release = threading.Event()
            t2_timed_out: list[bool] = []
            active_count = 0
            max_active = 0
            cnt_lock = threading.Lock()

            def _holder_thread() -> None:
                nonlocal active_count, max_active
                with acquire_lease(p, [0]):
                    with cnt_lock:
                        active_count += 1
                        max_active = max(max_active, active_count)
                    t1_entered.set()
                    t1_release.wait(timeout=5.0)
                    time.sleep(0.05)
                    with cnt_lock:
                        active_count -= 1

            def _contender_thread() -> None:
                nonlocal active_count, max_active
                t1_entered.wait(timeout=5.0)
                try:
                    with acquire_lease(p, [0], wait_timeout=0.0):
                        t2_timed_out.append(False)
                except TimeoutError:
                    t2_timed_out.append(True)
                t1_release.set()
                with acquire_lease(p, [0], wait_timeout=5.0):
                    with cnt_lock:
                        active_count += 1
                        max_active = max(max_active, active_count)
                    time.sleep(0.02)
                    with cnt_lock:
                        active_count -= 1

            th1 = threading.Thread(target=_holder_thread)
            th2 = threading.Thread(target=_contender_thread)
            th1.start()
            th2.start()
            th1.join(timeout=10.0)
            th2.join(timeout=10.0)
            self.assertEqual(t2_timed_out, [True], "Second thread must fail with TimeoutError when wait_timeout=0.0")
            self.assertEqual(max_active, 1, f"Two threads entered acquire_lease simultaneously (max_active={max_active})")

    def test_buddyinfo_2mib_parser(self) -> None:
        sample = "Node 0, zone Normal 10 5 2 0 0 0 0 0 0 4 2\n"
        res = parse_buddyinfo_2mib_mib(sample, page_size_bytes=4096)
        self.assertEqual(res["target_order"], 9)
        self.assertEqual(res["contiguous_2mib_mib"], 16)
        self.assertEqual(res["per_node_2mib_mib"], {"0": 16})
        # 64 KiB page kernel (e.g. aarch64): 64 KiB << 5 == 2 MiB
        sample_64k = "Node 0, zone Normal 0 0 0 0 0 3 1\n"
        res_64k = parse_buddyinfo_2mib_mib(sample_64k, page_size_bytes=65536)
        self.assertEqual(res_64k["target_order"], 5)
        self.assertEqual(res_64k["contiguous_2mib_mib"], 10)

    def test_resolve_main_repo_multi_hop_shared_clone_and_uma_gpu_procs(self) -> None:
        from kaze_kit.lock import query_gpu_processes, resolve_main_repo

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            main_r = root / "main"
            main_r.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=str(main_r), check=True)
            subprocess.run(["git", "config", "user.email", "t@kaze.local"], cwd=str(main_r), check=True)
            subprocess.run(["git", "config", "user.name", "Kaze"], cwd=str(main_r), check=True)
            (main_r / "a.txt").write_text("ok\n", encoding="utf-8")
            (main_r / "sub").mkdir()
            (main_r / "sub" / "b.txt").write_text("ok\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(main_r), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(main_r), check=True)

            hop1 = root / "land_tmp"
            hop2 = root / "build_tmp"
            subprocess.run(["git", "clone", "-q", "--shared", str(main_r), str(hop1)], check=True)
            subprocess.run(["git", "clone", "-q", "--shared", str(hop1), str(hop2)], check=True)
            self.assertEqual(resolve_main_repo(hop1), main_r.resolve())
            self.assertEqual(resolve_main_repo(hop2), main_r.resolve())
            self.assertEqual(resolve_main_repo(hop2 / "sub"), main_r.resolve())

        # UMA nvidia-smi returns `[Not Supported]` for used_memory while reporting valid PID & name!
        fake_proc = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="GPU-1111, 4215, python3, [Not Supported]\n",
            stderr="",
        )
        with patch("subprocess.run", return_value=fake_proc):
            q = query_gpu_processes([0])
            self.assertTrue(q["ok"])
            self.assertEqual(len(q["processes"]), 1)
            self.assertEqual(q["processes"][0]["pid"], "4215")
            self.assertIsNone(q["processes"][0]["used_mib"])

    def test_run_with_lease_readonly_sandbox_erofs_eacces(self) -> None:
        from kaze_kit.lock import PARENT_LEASE_ENV, ensure_lockfiles

        real_open = os.open
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ensure_lockfiles(p, [0], host_bench=False)
            for err_no in (errno.EROFS, errno.EACCES, errno.EPERM):
                def _ro_open(path: str, flags: int, mode: int = 0o777, *, _err: int = err_no) -> int:
                    if ".lease_" in os.path.basename(str(path)):
                        raise PermissionError(_err, os.strerror(_err))
                    return real_open(path, flags, mode)

                child_script = (
                    "import os, sys\n"
                    f"assert {PARENT_LEASE_ENV!r} not in os.environ\n"
                    "print('ro_sandbox_ok')\n"
                )
                with patch("kaze_kit.lock.os.open", side_effect=_ro_open):
                    rc = run_with_lease(p, [sys.executable, "-B", "-c", child_script], [0])
                self.assertEqual(rc, 0, f"run_with_lease failed under errno={err_no}")

            # Non-permission errors (e.g. ENOSPC) must still propagate rather than silently degrading.
            def _enospc_open(path: str, flags: int, mode: int = 0o777) -> int:
                if ".lease_" in os.path.basename(str(path)):
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real_open(path, flags, mode)

            with patch("kaze_kit.lock.os.open", side_effect=_enospc_open):
                with self.assertRaises(OSError) as cm:
                    run_with_lease(p, [sys.executable, "-B", "-c", "pass"], [0])
                self.assertEqual(cm.exception.errno, errno.ENOSPC)


class TestGatesAntiGoodhartV1Contract(_OfflineDeviceCase):
    def test_bench_compare_anti_goodhart_fail_closed_v1(self) -> None:
        # Adversarial NaN / Inf / empty dict / missing ref+cand must NEVER fail-open
        for bad_payload in (
            {},
            {"delta_pct": float("nan"), "ref": {}, "cand": {}},
            {"delta_pct": float("inf"), "ref": {}, "cand": {}},
            {"delta_pct": True, "ref": {}, "cand": {}},
            {"delta_pct": 10.0},  # missing ref/cand
        ):
            ok, _, _ = validate_bench_compare_anti_goodhart(bad_payload)
            self.assertFalse(ok, f"Must reject {bad_payload}")
            self.assertFalse(validate_bench_compare_anti_goodhart(bad_payload, is_guard=True)[0])
            self.assertFalse(validate_bench_compare_anti_goodhart(bad_payload, allow_neutral_warm=True)[0])

        guard_regress = {
            "delta_pct": -45.0,
            "consistent_pairs": True,
            "ref": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0, "load_ms": 5000.0, "rss_mib": 8000.0},
            "cand": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0, "load_ms": 5100.0, "rss_mib": 8010.0},
        }
        ok, reason, _ = validate_bench_compare_anti_goodhart(guard_regress, is_guard=True)
        self.assertFalse(ok)
        self.assertIn("guard_regressed", reason)

        # Neutral guard pass (~0% within noise) may have consistent_pairs=False and MUST pass!
        guard_neutral = {
            "delta_pct": -0.1,
            "consistent_pairs": False,
            "ref": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0, "load_ms": 5000.0, "rss_mib": 8000.0},
            "cand": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0, "load_ms": 5050.0, "rss_mib": 8010.0},
        }
        g_ok, g_reason, _ = validate_bench_compare_anti_goodhart(guard_neutral, is_guard=True)
        self.assertTrue(g_ok, g_reason)
        self.assertEqual(g_reason, "guard_pass")

        serve_gain = {
            "delta_pct": 14.5,
            "consistent_pairs": True,
            "ref": {"effective_context": 8192, "effective_seqs": 4, "dropped": 0, "load_ms": 5000.0, "rss_mib": 8000.0, "vram_static_mib": 12000.0},
            "cand": {"effective_context": 8192, "effective_seqs": 4, "dropped": 0, "load_ms": 4950.0, "rss_mib": 8010.0, "vram_static_mib": 11900.0},
        }
        ok, reason, tel = validate_bench_compare_anti_goodhart(serve_gain)
        self.assertTrue(ok, reason)
        self.assertEqual(tel["delta_pct"], 14.5)
        self.assertEqual(tel["cand_load_ms"], 4950.0)
        for side in ("ref", "cand"):
            for field in ("dropped", "effective_context", "effective_seqs"):
                incomplete = dict(serve_gain[side])
                del incomplete[field]
                for guard in (True, False):
                    ok, _, _ = validate_bench_compare_anti_goodhart({**serve_gain, side: incomplete}, is_guard=guard)
                    self.assertFalse(ok, (side, field, guard))
            for bad in ({"rss_mib": True}, {"load_ms": float("nan")}, {"weighted": 10**500},
                        {"weighted": 0}, {"effective_seqs": 0}, {"effective_context": 16384}):
                payload = {**serve_gain, side: {**serve_gain[side], **bad}}
                self.assertFalse(validate_bench_compare_anti_goodhart(payload)[0], bad)
        for bad in ({"consistent_pairs": 0}, {"screen_rejected": 0}, {"pass": False}, {"status": "error"},
                    {"delta_pct": 10**500}):
            self.assertFalse(validate_bench_compare_anti_goodhart({**serve_gain, **bad})[0], bad)

        bad_drop = {
            "delta_pct": 12.0,
            "ref": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0},
            "cand": {"effective_context": 32768, "effective_seqs": 4, "dropped": 1},
        }
        self.assertFalse(validate_bench_compare_anti_goodhart(bad_drop)[0])

        bad_clamp = {
            "delta_pct": 80.0,
            "ref": {"effective_context": 262144, "effective_seqs": 4, "dropped": 0},
            "cand": {"effective_context": 32768, "effective_seqs": 4, "dropped": 0},
        }
        self.assertFalse(validate_bench_compare_anti_goodhart(bad_clamp)[0])

    def test_logits_and_invariants_fail_closed_v1(self) -> None:
        for bad in (
            {},
            {"pass": "false", "logits": {"mean_kl": 0.0}},
            {"pass": True, "logits": {"mean_kl": float("nan")}},
            {"pass": True, "logits": {}},
            {"pass": True},
        ):
            self.assertFalse(validate_logits_verdict(bad, kl_limit=1e-3)[0], f"Must reject {bad}")

        v1_logits_fail = {
            "pass": True,
            "logits": {"mean_kl": 0.04, "median_kl": 0.002, "max_regret": 1.2, "regret_gt_1": 3, "flips": 3},
        }
        ok, reason, _ = validate_logits_verdict(v1_logits_fail, kl_limit=0.005)
        self.assertFalse(ok)
        self.assertIn("mean_kl_exceeded", reason)
        ok2, reason2, _ = validate_logits_verdict(v1_logits_fail, kl_limit=0.05, max_regret_1=0)
        self.assertFalse(ok2)
        self.assertIn("regret_gt_1_exceeded", reason2)

        v1_logits_ok = {
            "pass": True,
            "logits": {"mean_kl": 0.0005, "median_kl": 0.0001, "max_regret": 0.0, "regret_gt_1": 0, "flips": 0},
        }
        self.assertTrue(validate_logits_verdict(v1_logits_ok, kl_limit=0.005, max_regret_1=0)[0])

        # Strict v1 `invariants[].{id, status}` + `pass: true` + whitelist
        ok_inv, _, _ = validate_invariants_verdict({
            "pass": True,
            "invariants": [
                {"id": "I1", "status": "pass"},
                {"id": "I5", "status": "not_applicable"},
            ],
        })
        self.assertTrue(ok_inv)
        self.assertFalse(validate_invariants_verdict({"invariants": [{"id": "I1", "status": "pass"}]})[0])
        for bad_status in ("fail", "skip", "error", "timeout"):
            ok_bad, _, _ = validate_invariants_verdict({
                "pass": True,
                "invariants": [
                    {"id": "I1", "status": "pass"},
                    {"id": "I4", "status": bad_status},
                ],
            })
            self.assertFalse(ok_bad, f"Must reject invariant status={bad_status}")

    def test_campaign_chooses_first_selected_gpu_from_inventory(self) -> None:
        from kaze_kit.campaign import _resolve_target_key

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / ".kaze").mkdir()
            (repo / ".kaze" / "machine.toml").write_text(
                '[gpu]\nindex=0\nsm="primary"\n[[gpus]]\nindex=1\nsm="secondary"\n[host]\nisa="host"\n',
                encoding="utf-8",
            )
            self.assertEqual(_resolve_target_key(repo, "kaze-edge", {}, [1,0]), "secondary-host")
            self.assertEqual(_resolve_target_key(repo, "kaze-edge", {}, [0,1]), "primary-host")
            with self.assertRaises(ValueError):
                _resolve_target_key(repo, "kaze-edge", {}, [1,2])

    def test_spec_workloads_require_real_replayable_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "workload.toml"
            sc = '[[scenarios]]\nname="s"\nphase="spec_decode"\ncontext=8\nrows=4\n'
            for invalid in (
                "", "tokens = [1,2]", "tokens = [1,2,3,-1]", 'prompt = ""', "tokens = 4",
                'tokens = 3\nprompt = "x"', 'tokens = true\nprompt = "x"', 'tokens = [1,2,3,4]\nprompt = "x"',
            ):
                path.write_text(sc + invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_edge_workload(path)
            for valid in ("tokens = [1,2,3,4]", 'prompt = "representative text"'):
                path.write_text(sc + valid, encoding="utf-8")
                validate_edge_workload(path)

    def test_g0_g1_g2_g4_and_record_anchor(self) -> None:
        calls: list[str] = []

        class _FakeAdapter:
            runtime_name = "kaze-core"

            def cmd_verify(self, *_a, **_kw) -> list[str]:
                return ["fake", "verify"]

            def cmd_test_span(self, *_a, **_kw) -> list[str]:
                return ["fake", "span"]

            def cmd_test_logits_check(self, *_a, **_kw) -> list[str]:
                return ["fake", "logits"]

            def cmd_test_logits_record(self, *_a, **_kw) -> list[str]:
                return ["fake", "record"]

            def cmd_bench_compare(self, *_a, **_kw) -> list[str]:
                return ["fake", "bench"]

            def run_json(self, cmd: list[str], **_kw) -> CommandResult:
                calls.append(cmd[1])
                if cmd[1] == "verify":
                    return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})
                if cmd[1] == "span":
                    return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})
                if cmd[1] == "logits":
                    return CommandResult(cmd, 0, "{}", "", {"pass": True, "logits": {"mean_kl": 1e-5, "median_kl": 1e-6}})
                if cmd[1] == "record":
                    return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})
                side = {"dropped": 0, "effective_context": 16, "effective_seqs": 1}
                return CommandResult(cmd, 0, "{}", "", {
                    "delta_pct": 5.0, "consistent_pairs": True, "ref": side, "cand": side,
                })

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            anc = p / "anchor"
            adp = _FakeAdapter()

            # G0 accepts live `status == "ok"` and fails closed if require_check_script=True without check.py
            v_g0_missing = run_g0_static(p, adp, p / "m.json", p / "k", require_check_script=True)  # type: ignore[arg-type]
            self.assertFalse(v_g0_missing.passed)
            v_g0_ok = run_g0_static(p, adp, p / "m.json", p / "k")  # type: ignore[arg-type]
            self.assertTrue(v_g0_ok.passed)

            # record-anchor creates anchor dir and runs adapter
            v_rec = run_record_anchor(p, adp, p / "m.json", p / "k", [p / "w"], anc)  # type: ignore[arg-type]
            self.assertTrue(v_rec.passed)
            self.assertTrue(anc.is_dir())

            # G2 modes + live `verdict: "pass"`
            calls.clear()
            v_skip = run_g2_fast_correctness(
                p, adp, None, p / "c.json", None, p / "ck", [p / "w"], anc, skip_span=True  # type: ignore[arg-type]
            )
            self.assertTrue(v_skip.passed)
            self.assertEqual(calls, ["logits"])

            calls.clear()
            v_lf = run_g2_fast_correctness(
                p, adp, p / "r.json", p / "c.json", p / "rk", p / "ck", [p / "w"], anc, logits_first=True  # type: ignore[arg-type]
            )
            self.assertTrue(v_lf.passed)
            self.assertEqual(calls, ["logits", "span"])

            # G4 must fail closed when guard_workload is explicitly specified but missing
            (p / "serve.toml").write_text("samples = 12\n", encoding="utf-8")
            v_missing_guard = run_g3_g4_abba(
                p, adp, p / "r.json", p / "c.json", p / "rk", p / "ck",  # type: ignore[arg-type]
                p / "serve.toml", p / "nonexistent_guard.toml", [p / "w"],
            )
            self.assertFalse(v_missing_guard.passed)
            self.assertTrue(v_missing_guard.reason.startswith("missing_guard_workload"), v_missing_guard.reason)

            implicit = run_g3_g4_abba(
                p, adp, p / "r.json", p / "c.json", p / "rk", p / "ck",
                p / "serve.toml", None, [p / "w"],
            )
            self.assertFalse(implicit.passed)
            self.assertEqual(implicit.reason, f"missing_guard_workload:{p / 'workloads' / 'guard.toml'}")

            # G1 unit runner: test script without `def test_*` under pytest rc=5 fallback
            (p / "tests" / "unit").mkdir(parents=True)
            (p / "tests" / "unit" / "test_script_only.py").write_text("print('direct-ok')\n", encoding="utf-8")
            v_g1 = run_g1_unit(p, cpu_only=True)
            self.assertTrue(v_g1.passed, v_g1.reason)
            unit = p / "tests" / "unit" / "test_script_only.py"
            unit.write_text(
                "import os\nassert os.environ['CUDA_VISIBLE_DEVICES'] == '4,2'\n"
                "assert os.environ['KAZE_CPU_ONLY'] == '0'\n"
                f"assert os.environ['KAZE_KERNELS_DIR'] == {str(p.resolve())!r}\n"
            )
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,4", "KAZE_CPU_ONLY": "1"}):
                masked = run_g1_unit(p, gpu="1,0", kernels_dir=p)
                self.assertTrue(masked.passed, masked.details)
                self.assertEqual(masked.details["visible_devices"], ["4", "2"])
                self.assertTrue(any(path.endswith("gpu4.lock") for path in peek_locks(p, [1])["checked"]))
                with self.assertRaises(ValueError):
                    run_g1_unit(p, gpu="2")

    def test_run_g0_static_forwards_kernels_flag(self) -> None:
        class _FakeAdapter:
            runtime_name = "kaze-edge"

            def cmd_verify(self, *_a, **_kw) -> list[str]:
                return ["fake", "verify"]

            def run_json(self, cmd: list[str], **_kw) -> CommandResult:
                return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "scripts").mkdir(parents=True)
            captured = p / "captured_args.json"
            (p / "scripts" / "check.py").write_text(
                "import json, pathlib, sys\n"
                f"pathlib.Path({str(captured)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n",
                encoding="utf-8",
            )
            manifest = p / "m.json"
            manifest.write_text("{}", encoding="utf-8")
            custom_kernels = p / "custom_kernels"
            custom_kernels.mkdir()

            v = run_g0_static(p, _FakeAdapter(), manifest, custom_kernels, gpu="1,0", profile="serve")  # type: ignore[arg-type]
            self.assertTrue(v.passed, v.reason)
            argv = json.loads(captured.read_text(encoding="utf-8"))
            self.assertEqual(argv[argv.index("--repo-root") + 1], str(p.resolve()))
            self.assertEqual(argv[argv.index("--manifest") + 1], str(manifest.resolve()))
            self.assertEqual(argv[argv.index("--kernels") + 1], str(custom_kernels.resolve()))
            self.assertEqual(argv[argv.index("--gpu") + 1], "1,0")
            self.assertEqual(argv[argv.index("--profile") + 1], "serve")

            # When kernels_dir does not exist, --kernels must NOT be forwarded.
            captured.unlink()
            missing_kernels = p / "nonexistent_kernels"
            v2 = run_g0_static(p, _FakeAdapter(), manifest, missing_kernels)  # type: ignore[arg-type]
            self.assertTrue(v2.passed, v2.reason)
            argv2 = json.loads(captured.read_text(encoding="utf-8"))
            self.assertNotIn("--kernels", argv2)


class TestFourModalRooflineAndCalibrate(unittest.TestCase):
    def test_scoring_does_not_truncate_to_top_k(self) -> None:
        rows = ["Name,Total Time (ns)"]
        specs = {}
        for i in range(20):
            name = f"kernel_{i}"
            rows.append(f"{name},{1000000 if i < 10 else 900000}")
            specs[name] = {"vram_read_bytes": 99.5e6 if i < 10 else 1e6}
        hardware = {"gpu": {"vram_read_gbps": 100, "graph_node_overhead_us": 5}}
        reports = []
        for top in (0, 10, 20):
            summary = parse_nsys_csv_summary("\n".join(rows), step_wall_ms=19, top_k=top)
            self.assertEqual(len(summary["top_kernels"]), top)
            measured, wall, union = _extract_measured_ops(summary)
            self.assertEqual(len(measured), 20)
            reports.append(analyze_roofline(hardware, specs, measured, wall, union))
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[1], reports[2])
        self.assertEqual(reports[0]["stage_verdict"], "OPEN_OPTIMIZE")
        self.assertAlmostEqual(reports[0]["total_recoverable_e2e_pct"], 46.6)
        legacy = parse_nsys_csv_summary("\n".join(rows), step_wall_ms=19)
        for field in ("ops", "kernel_count"):
            legacy.pop(field)
        with self.assertRaisesRegex(ValueError, "Incomplete kernel coverage"):
            _extract_measured_ops(legacy)
        with self.assertRaises(ValueError):
            analyze_roofline(hardware, specs, {})
        with self.assertRaises(ValueError):
            analyze_roofline(hardware, specs, {"kernel_1": float("nan")})

    def test_profile_requires_numeric_durations_and_integer_coverage(self) -> None:
        for invalid in (True, "1", None, -1, float("inf"), float("nan"), 10**500):
            for profile in (
                {"kernel": invalid},
                {"ops": {"kernel": invalid}},
                {"ops": {"kernel": 1}, "gpu_kernel_ms": invalid},
                {"ops": {"kernel": 1}, "kernel_count": invalid},
                {"top_kernels": [{"kernel": "kernel", "per_step_ms": invalid}], "gpu_kernel_ms": 1},
            ):
                with self.subTest(profile=profile), self.assertRaises(ValueError):
                    _extract_measured_ops(profile)
        for key in ("step_wall_ms", "gpu_union_active_ms"):
            with self.assertRaises(ValueError):
                analyze_roofline({}, {}, {"kernel": 1}, **{key: True})
        with self.assertRaises(ValueError):
            analyze_roofline({}, {}, {"kernel": True})

    def test_no_bandwidth_means_unknown_cost(self) -> None:
        for bw in (None, 0, -1, float("inf"), float("nan")):
            machine = {"bandwidth": {"nvme_odirect_read_gbps": bw}}
            report = analyze_roofline(machine, {"io": {"nvme_bytes": 100e6}}, {"io": 21})
            self.assertEqual(report["stage_verdict"], "NEEDS_CALIBRATION")
            self.assertIsNone(report["total_recoverable_e2e_pct"])
            self.assertIsNone(report["ops"][0]["sol_pct"])
            self.assertIn("n/a", render_roofline_markdown(report))
        machine = {"nvme": {"seq_read_gbps": 5}}
        for traffic in ({"nvme_write_bytes": 1}, {"nvme_bytes": 1, "nvme_access": "random_4k"},
                        {"pcie_bytes": 1}, {"cpu_dram_bytes": 1}, {"vram_read_bytes": 1}):
            self.assertEqual(analyze_roofline(machine, {"op": traffic}, {"op": 21})["uncalibrated_ops"], ["op"])
        report = analyze_roofline(machine, {"io": {"nvme_bytes": 100e6}}, {"io": 21})
        self.assertEqual(report["ops"][0]["floor_ms"], 20.0)

    def test_gemm_shape_must_cover_measured_operator(self) -> None:
        points = [{"m": 2, "n": 4, "k": 8, "tflops": 2}, {"m": 4, "n": 4, "k": 8, "tflops": 4}]
        gpu = {"graph_node_overhead_us": 1, "gemm_sol_tflops": {"bf16": {"gemm": points}}}
        spec = {"gemm_m": 3, "gemm_n": 4, "gemm_k": 8, "flops": 3e9}
        rep = analyze_roofline({"gpu": gpu}, {"op": spec}, {"op": 1.1})
        self.assertEqual(rep["ops"][0]["floor_ms"], 1.001)
        for change in ({"gemm_n": 5}, {"gemm_k": 7}, {"gemm_m": 8}):
            rep = analyze_roofline({"gpu": gpu}, {"op": {**spec, **change}}, {"op": 1.1})
            self.assertEqual(rep["stage_verdict"], "NEEDS_CALIBRATION")

    def test_modal_ceilings_live_machine_toml_cpu_op_and_subms_decode(self) -> None:
        # 1) kaze-edge machine.toml `[bandwidth]` 8-key parsing
        with tempfile.TemporaryDirectory() as td:
            mt = Path(td) / "machine.toml"
            mt.write_text(
                "[gpu]\nsm = 'sm_89'\nsm_count = 128\n"
                "[bandwidth]\n"
                "vram_gbps = 960.0\n"
                "dram_gpu_local_gbps = 90.0\n"
                "dram_all_numa_gbps = 140.0\n"
                "pcie_h2d_solo_gbps = 26.0\n"
                "pcie_h2d_overlap_gbps = 18.0\n"
                "cpu_moe_overlap_gbps = 72.0\n"
                "nvme_odirect_read_gbps = 6.5\n"
                "nvme_odirect_write_gbps = 4.2\n",
                encoding="utf-8",
            )
            c = load_hardware_ceilings(machine_path=mt)
            self.assertEqual(c["gpu"]["vram_read_gbps"], 960.0)
            self.assertEqual(c["host"]["dram_gbps"], 140.0)
            self.assertEqual(c["host"]["cpu_overlap_gbps"], 72.0)
            self.assertEqual(c["pcie"]["h2d_solo_gbps"], 26.0)
            self.assertEqual(c["pcie"]["h2d_overlap_gbps"], 18.0)
            self.assertEqual(c["nvme"]["seq_read_gbps"], 6.5)

        # 2) Pure CPU op MUST NOT be misattributed to gpu_compute or GPU launch_ms;
        #    defaults to dram_gpu_local_gbps (90), using dram_all_numa_gbps (140) only for numa_tp.
        cpu_spec = [{"name": "example_cpu_scale", "modality": "streaming", "cpu_dram_bytes": 90e6, "flops": 2048}]
        cpu_rep = analyze_roofline(c, cpu_spec, {"example_cpu_scale": 1.05}, step_wall_ms=1.05)
        op0 = cpu_rep["ops"][0]
        self.assertEqual(op0["engine"], "cpu_dram")
        self.assertAlmostEqual(op0["floor_ms"], 1.0, places=3)
        self.assertEqual(op0["verdict"], "CLOSED")

        cpu_tp_spec = [{"name": "tp_cpu", "modality": "streaming", "cpu_dram_bytes": 140e6, "numa": "numa_tp"}]
        cpu_tp_rep = analyze_roofline(c, cpu_tp_spec, {"tp_cpu": 1.05}, step_wall_ms=1.05)
        self.assertAlmostEqual(cpu_tp_rep["ops"][0]["floor_ms"], 1.0, places=3)
        self.assertEqual(cpu_tp_rep["ops"][0]["verdict"], "CLOSED")

        # 3) Fast sub-ms 25%-SOL decode (10 ops * 0.06ms, floor 0.015ms, gap 0.045ms < 0.05ms) MUST NOT false-converge
        fast_machine = {"gpu": {"vram_read_gbps": 1000.0, "vram_write_gbps": 1000.0, "sm_count": 64}}
        fast_specs = [{"name": f"op_{i}", "modality": "streaming", "vram_read_bytes": 15e6, "launch_overhead_ms": 0.0} for i in range(10)]
        fast_meas = {f"op_{i}": 0.060 for i in range(10)}
        fast_rep = analyze_roofline(fast_machine, fast_specs, fast_meas, step_wall_ms=0.60)
        self.assertFalse(fast_rep["converged"])
        self.assertAlmostEqual(fast_rep["total_recoverable_e2e_pct"], 75.0, places=1)

        # 4) Uncalibrated GEMM dtype emits NEEDS_CALIBRATION (never fake 150 TFLOPS), bw=0 no ZeroDivisionError
        uncal_specs = [{"name": "fp8_gemm", "modality": "small_m_tc", "dtype": "fp8", "gemm_m": 16, "flops": 100e9}]
        uncal_rep = analyze_roofline({"gpu": {"vram_read_gbps": 0.0, "vram_write_gbps": 0.0}}, uncal_specs, {"fp8_gemm": 0.5}, step_wall_ms=0.5)
        self.assertEqual(uncal_rep["ops"][0]["verdict"], "NEEDS_CALIBRATION")
        self.assertEqual(uncal_rep["stage_verdict"], "NEEDS_CALIBRATION")
        self.assertFalse(uncal_rep["converged"])

        # 5) Multi-engine overlap caps total_recoverable_e2e_pct <= 100% and flags overlap
        ov_specs = [
            {"name": "gpu_op", "modality": "streaming", "vram_read_bytes": 100e6, "launch_overhead_ms": 0.0},
            {"name": "cpu_op", "modality": "streaming", "cpu_dram_bytes": 10e6},
            {"name": "pcie_op", "modality": "streaming", "pcie_bytes": 5e6},
        ]
        ov_rep = analyze_roofline(c, ov_specs, {"gpu_op": 6.0, "cpu_op": 8.0, "pcie_op": 6.0}, step_wall_ms=10.0)
        self.assertTrue(ov_rep["multi_engine_overlap_detected"])
        self.assertLessEqual(ov_rep["total_recoverable_e2e_pct"], 100.0)

        # 6) Streaming VRAM op with flops > 0 and no gemm_sol_tflops MUST NOT emit false NEEDS_CALIBRATION,
        #    while small_m_tc op without gemm_sol_tflops STILL emits NEEDS_CALIBRATION!
        no_gemm_machine = {"gpu": {"vram_read_gbps": 1000.0, "vram_write_gbps": 1000.0}}
        stream_flops_specs = [
            {
                "name": "rms_norm_elem",
                "modality": "streaming",
                "vram_read_bytes": 50e6,
                "vram_write_bytes": 50e6,
                "flops": 2e9,
                "launch_overhead_ms": 0.0,
            }
        ]
        stream_rep = analyze_roofline(no_gemm_machine, stream_flops_specs, {"rms_norm_elem": 0.105}, step_wall_ms=0.105)
        self.assertEqual(stream_rep["uncalibrated_ops"], [])
        self.assertEqual(stream_rep["ops"][0]["engine"], "gpu_vram")
        self.assertAlmostEqual(stream_rep["ops"][0]["floor_ms"], 0.1, places=4)
        self.assertEqual(stream_rep["ops"][0]["verdict"], "CLOSED")
        self.assertNotEqual(stream_rep["stage_verdict"], "NEEDS_CALIBRATION")

        tc_uncal = analyze_roofline(
            no_gemm_machine,
            [{"name": "proj_tc", "modality": "small_m_tc", "vram_read_bytes": 10e6, "flops": 50e9}],
            {"proj_tc": 0.5},
            step_wall_ms=0.5,
        )
        self.assertEqual(tc_uncal["uncalibrated_ops"], ["proj_tc"])
        self.assertEqual(tc_uncal["stage_verdict"], "NEEDS_CALIBRATION")

    def test_calibrate_helpers_nccl_and_hw_profile_merge(self) -> None:
        for fname in ("bw_bench.cu", "gemm_bench.cu", "microarch_bench.cu"):
            self.assertTrue((MICROBENCH_DIR / fname).is_file())

        # Header-aware NCCL stdout with AND without `root` column
        nccl_no_root = (
            "#       size         count      type   redop     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
            "     1048576        524288      half     sum    10.00  104.86  157.29      0     9.50  110.38  165.56      0\n"
        )
        nccl_with_root = (
            "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
            "     1048576        524288      half     sum      -1    10.00  104.86  157.29      0     9.50  110.38  165.56      0\n"
        )
        self.assertEqual(parse_nccl_stdout(nccl_no_root, 4)["points"][0]["busbw_gbps"], 157.29)
        self.assertEqual(parse_nccl_stdout(nccl_with_root, 4)["points"][0]["busbw_gbps"], 157.29)

        rw = build_rw_map([
            {"name": "memset", "read_frac": 0.0, "p50_gbps": 9999.0},
            {"name": "write", "read_frac": 0.0, "p50_gbps": 700.0},
            {"name": "read", "read_frac": 1.0, "p50_gbps": 1000.0},
        ])
        self.assertEqual(rw, {"0.000": 700.0, "1.000": 1000.0})
        self.assertTrue(_is_nvfp4_csv_row({"SFA": "ue4m3", "SFB": "ue4m3", "sf_vec_size": "16"}))
        merged = merge_gemm_sol(
            {"bf16": {"gemm": [{"m": 64, "tflops": 120.0, "l2_flush": "cold"}]}},
            {"bf16": {"gemm": [{"m": 64, "tflops": 200.0, "l2_flush": "warm"}, {"m": 128, "tflops": 180.0, "l2_flush": "cold"}]}},
        )
        self.assertEqual([p["tflops"] for p in merged["bf16"]["gemm"]], [120.0, 180.0])

    def test_uma_roofline_dtype_aliases_kernel_symbols_and_arm_profile_regexes(self) -> None:
        # 1) UMA `integrated: true` propagated from hw_profile.json + `uma_fold` vs `uma_joint`
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "hw_profile.json"
            hp.write_text(
                json.dumps(
                    {
                        "device": {"integrated": True, "sm_arch": "sm_121", "sm_count": 48},
                        "vram_bw_by_rw_gbps": {"1.000": 240.0, "0.000": 200.0},
                        "microarch": {"graph_node_overhead_us": 2.0, "launch_overhead_us": 6.0},
                        "gemm_sol_tflops": {
                            "fp8": {"gemm": [{"m": 64, "tflops": 180.0}]},
                            "nvfp4": {"gemm": [{"m": 64, "tflops": 360.0}]},
                            "fp16": {"gemm": [{"m": 64, "tflops": 90.0}]},
                            "int8": {"gemm": [{"m": 64, "tflops": 180.0}]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            uma_ceil = load_hardware_ceilings(hw_profile_path=hp)
        self.assertTrue(uma_ceil["gpu"]["integrated"])

        # With `uma_fold: true`, pcie_bytes is skipped; GPU+CPU contention uses `uma_joint`
        uma_specs = [
            {
                "name": "folded_moe",
                "modality": "streaming",
                "uma_fold": True,
                "vram_read_bytes": 120e6,
                "pcie_bytes": 120e6,
                "cpu_dram_bytes": 120e6,
                "launch_overhead_ms": 0.0,
                "kernel_symbols": ["k_moe_a", "k_moe_b"],
            },
            {
                "name": "fp4_proj",
                "modality": "small_m_tc",
                "dtype": "fp4e2m1",
                "gemm_m": 64,
                "flops": 360e9,
                "launch_overhead_ms": 0.0,
            },
            {
                "name": "nvme_spill",
                "modality": "streaming",
                "engine": "nvme",
                "nvme_write_bytes": 4.0e6,
            },
        ]
        uma_ceil["nvme"] = {"seq_read_gbps": 6.0, "seq_write_gbps": 4.0}
        # Pipe raw NSYS kernel symbols (`k_moe_a` + `k_moe_b` aggregate into `folded_moe`) and pass exact `gpu_union_active_ms`
        rep = analyze_roofline(
            uma_ceil,
            uma_specs,
            {"k_moe_a": 0.8, "k_moe_b": 0.8, "fp4_proj": 1.05, "nvme_spill": 1.05},
            step_wall_ms=3.8,
            gpu_union_active_ms=3.7,
        )
        self.assertTrue(rep["integrated_uma"])
        self.assertEqual(rep["missing_specs"], [])
        self.assertEqual(rep["uncalibrated_ops"], [])
        self.assertAlmostEqual(rep["sync_bubble_ms"], 0.1, places=3)
        by_name = {o["name"]: o for o in rep["ops"]}
        # folded_moe: 120MB GPU + 120MB CPU on 240 GB/s unified bus => 1.0ms uma_joint floor (pcie_bytes ignored!)
        self.assertEqual(by_name["folded_moe"]["engine"], "uma_joint")
        self.assertEqual(by_name["folded_moe"]["modality"], "uma_joint")
        self.assertAlmostEqual(by_name["folded_moe"]["floor_ms"], 1.0, places=3)
        self.assertAlmostEqual(by_name["folded_moe"]["actual_ms"], 1.6, places=3)
        # fp4e2m1 alias resolved to nvfp4 360 TFLOPS -> 1.0ms floor -> CLOSED
        self.assertEqual(by_name["fp4_proj"]["engine"], "gpu_compute")
        self.assertAlmostEqual(by_name["fp4_proj"]["floor_ms"], 1.0, places=3)
        self.assertEqual(by_name["fp4_proj"]["verdict"], "CLOSED")
        # nvme_write_bytes 4 MB @ 4 GB/s -> 1.0ms floor
        self.assertEqual(by_name["nvme_spill"]["engine"], "nvme")
        self.assertAlmostEqual(by_name["nvme_spill"]["floor_ms"], 1.0, places=3)

        # A baseline target does not have a required vector opcode.
        scalar = " 0:\t90\tnop\n"
        export = "0000000000001000 T kaze_edge_cpu_abi_version\n"
        self.assertTrue(audit_cpu_so_text(export, scalar, expected_isa="scalar", base_family=True)["pass"])
        self.assertFalse(audit_cpu_so_text(export, "", expected_isa="scalar")["pass"])
        self.assertFalse(audit_cpu_so_text("", scalar, expected_isa="scalar")["pass"])
        self.assertFalse(audit_cpu_so_text(export + " U malloc\n", scalar, expected_isa="scalar")["pass"])
        self.assertFalse(audit_cpu_so_text(export, scalar, expected_isa="scalar", forbidden_isa=["nop"])["pass"])

        # 2) SIMD regex hardening (`avx2` rejects scalar XMM FMA, `neon` rejects scalar fmul/fadd, `dotprod`, `sve2` rejects NEON/SVE1)
        nm_ok = "0000000000001000 T kaze_edge_cpu_abi_version\n"
        self.assertTrue(audit_cpu_so_text(nm_ok, " 0:\tc4\tvfmadd231ps %ymm0,%ymm1,%ymm2\n", expected_isa="avx2")["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\tc4\tvfmadd231ss %xmm0,%xmm1,%xmm2\n", expected_isa="avx2")["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\t1e20\tfmul s0, s1, s2\n 4:\t1e21\tfadd s0, s0, s3\n", expected_isa="neon")["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, " 0:\t4e20\tadd v0.16b, v1.16b, v2.16b\n", expected_isa="neon")["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, " 0:\t4e80\tsdot v0.4s, v1.16b, v2.16b\n", expected_isa="dotprod")["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, " 0:\t6e40\tbfmmla v0.4s, v1.8h, v2.8h\n", expected_isa="bf16")["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\t6e40\tbfmmla v0.4s, v1.8h, v2.8h\n", expected_isa="sve2")["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\t25a0\tptrue p0.s\n", expected_isa="sve2")["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, " 0:\t4400\tsmlalb z0.s, z1.h, z2.h\n", expected_isa="sve2")["pass"])
        # Unknown expected_isa, empty objdump, and symbol-name spoofing (`<sdot>`) must all fail closed
        self.assertFalse(audit_cpu_so_text(nm_ok, "", expected_isa=None)["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\t4e80\tsdot v0.4s, v1.16b, v2.16b\n", expected_isa="avx512f")["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, " 0:\t9400\tbl 100 <sdot>\n", expected_isa="dotprod")["pass"])
        self.assertFalse(audit_ptxas_and_sass("Used 32 registers\n", "", forbidden_sass=[r"\bWGMMA\b"])["pass"])

        # 3) NCU UMA memory throughput fallback (`gpu__compute_memory_throughput`)
        diff = compare_ncu_reports(
            {"kernels": [{"kernel": "k1", "metrics": {"gpu__time_duration.sum": 100.0}}]},
            {
                "kernels": [
                    {
                        "kernel": "k1",
                        "metrics": {
                            "gpu__time_duration.sum": 80.0,
                            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": 88.5,
                        },
                    }
                ]
            },
        )
        self.assertEqual(diff["comparisons"][0]["dram_sol_pct"], 88.5)


class TestProfileAndTrace(unittest.TestCase):
    def test_static_audit_ptxas_empty_lmem_and_4col_objdump_isa(self) -> None:
        # Empty inputs fail closed
        self.assertFalse(audit_ptxas_and_sass("", "", forbidden_sass=[r"\bUTMALDG\b"])["pass"])
        # One entry has two headers. Recompiling it still produces a second record.
        entry = "Compiling entry function 'step'\nFunction properties for step\n"
        entries = audit_ptxas_and_sass(
            entry + "Used 10 registers\n" + entry + "Used 14 registers\n"
            "Function properties for helper\nUsed 6 registers\n"
        )
        self.assertEqual([(k["kernel"], k["regs"]) for k in entries["kernels"]],
                         [("step", 10), ("step", 14), ("helper", 6)])

        # Non-inlined device function `Function properties for` + `bytes lmem` caught
        ptxas = (
            "Function properties for dev_helper\n"
            "0 bytes stack frame, 32 bytes lmem, 0 bytes spill stores\n"
            "Compiling entry function 'k1'\n"
            "0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "Used 64 registers\n"
        )
        res = audit_ptxas_and_sass(ptxas, "UTMALDG R0, [R2]", forbidden_sass=[r"\bUTMALDG\b"])
        self.assertFalse(res["pass"])
        codes = {v["code"] for v in res["violations"]}
        self.assertIn("SASS_LOCAL_SPILL", codes)
        self.assertIn("FORBIDDEN_SASS", codes)

        # Weak symbol `w pthread_create` caught
        cpu_weak = audit_cpu_so_text("0000 T kaze_edge_cpu_abi_version\n                 w pthread_create\n", "  0:\t90\tvfmadd231ps\tymm0, ymm1, ymm2\n", expected_isa="avx2")
        self.assertFalse(cpu_weak["pass"])
        self.assertTrue(any(v["code"] == "FORBIDDEN_HOT_PATH_SYMBOL" for v in cpu_weak["violations"]))

        # 4-column GNU/LLVM objdump (addr \t hex \t mnemonic \t operands) preserves `z0.s` / `zmm0`!
        for isa, disasm in (
            ("neon", "  0:\t6e21dc00\tfmul\tv0.4s, v0.4s, v1.4s\n"),
            ("sve", "  0:\t65a10000\tfmla\tz0.s, p0/m, z1.s, z2.s\n"),
            ("sve2", "  0:\t44610000\tsqrdmlah\tz0.h, z1.h, z2.h\n"),
            ("avx512_vnni", "  0:\t62f2\tvpdpbusd\tzmm0, zmm1, zmm2\n"),
            ("avx_vnni", "  0:\tc4e2\tvpdpbusd\tymm0, ymm1, ymm2\n"),
            ("amx", "  0:\tc4e2\ttdpbf16ps\ttmm0, tmm1, tmm2\n"),
        ):
            ok_isa = audit_cpu_so_text("0000000000001000 T kaze_edge_cpu_abi_version\n", disasm, expected_isa=isa)
            self.assertTrue(ok_isa["pass"], f"Expected ISA `{isa}` to pass on {disasm!r}: {ok_isa}")

        # SVE must REJECT plain NEON `fmla v0.4s`; AVX512_VNNI must REJECT `ymm`!
        self.assertFalse(audit_cpu_so_text("0000 T kaze_edge_cpu_abi_version\n", "  0:\t4e21cc00\tfmla\tv0.4s, v1.4s, v2.4s\n", expected_isa="sve")["pass"])
        self.assertFalse(audit_cpu_so_text("0000 T kaze_edge_cpu_abi_version\n", "  0:\tc4e2\tvpdpbusd\tymm0, ymm1, ymm2\n", expected_isa="avx512_vnni")["pass"])

    def test_ncu_raw_wide_csv_stalled_median_and_sqlite_nsys_union(self) -> None:
        # Real NCU `--page raw --csv` with leading `[INFO]`, units row, `stalled_`, and 3 launches
        raw_base = (
            "[INFO] Connecting to process...\n"
            '"ID","Kernel Name","Grid Size","Block Size","gpu__time_duration.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"\n'
            '"","","","","nsecond","%","%"\n'
            '"0","void moe<128, 64>(half*)","(64,1,1)","(256,1,1)","100000","42.0","55.0"\n'
            '"1","void moe<128, 64>(half*)","(64,1,1)","(256,1,1)","102000","43.0","56.0"\n'
            '"2","void moe<128, 64>(half*)","(64,1,1)","(256,1,1)","104000","44.0","57.0"\n'
        )
        raw_cand = (
            '"ID","Kernel Name","Grid Size","Block Size","gpu__time_duration.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"\n'
            '"","","","","usecond","%","%"\n'
            '"0","void moe<128, 64>(half*)","(64,1,1)","(256,1,1)","76.5","62.0","31.0"\n'
        )
        pa = parse_ncu_metrics(raw_base)
        pb = parse_ncu_metrics(raw_cand)
        self.assertEqual(len(pa["kernels"]), 1)
        self.assertAlmostEqual(pa["kernels"][0]["metrics"]["gpu__time_duration.sum"], 102.0)  # median of 100,102,104
        diff = compare_ncu_reports(pa, pb)
        self.assertEqual(diff["comparisons"][0]["speedup_pct"], 25.0)
        self.assertTrue(len(diff["comparisons"][0]["top_stalls"]) >= 1)

        # `extract_line_stalls` skips aggregate `Not-issued` col & `"."` cells
        src_csv = (
            '"Address","Source","Warp Stall Sampling (All Samples)","Warp Stall Sampling (Not-issued Samples)","Warp Stall Long Scoreboard"\n'
            '"0x10","kernels/moe.cu:42","120","100","90"\n'
            '"0x20","kernels/moe.cu:58",".",".","."\n'
        )
        stalls = extract_line_stalls(src_csv, top_k=5)
        self.assertEqual(stalls["total_samples"], 120.0)
        self.assertEqual(stalls["hotspots"][0]["dominant_stall"], "Warp Stall Long Scoreboard")

        # NSYS msec/usec unit parsing + exact SQLite interval union
        kern_ms = '"Time (%)","Total Time (msec)","Instances","Name"\n"60.0","6.0","1","k_a"\n'
        mem_us = '"Time (%)","Total Time (usec)","Count","Operation"\n"40.0","4000.0","1","HtoD"\n'
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "step.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
            con.execute("INSERT INTO StringIds VALUES (1, 'k_gemm_bf16')")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER)")
            # Kernel [0, 6ms], overlapping Memcpy [2ms, 6ms] -> exact union is 6ms (NOT 10ms!), leaving 40% bubble!
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 6000000, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2000000, 6000000)")
            con.commit()
            con.close()
            union_res = _query_sqlite_union_active_ns(db)
            self.assertIsNotNone(union_res)
            assert union_res is not None
            self.assertEqual(union_res[0], 6_000_000)
            ns_sq = summarize_nsys_rep_file(db, step_wall_ms=10.0, steps=1)
            self.assertTrue(ns_sq["exact_interval_union"])
            self.assertAlmostEqual(ns_sq["sync_bubble_pct"], 40.0)
            self.assertEqual(ns_sq["top_kernels"], [{"kernel": "k_gemm_bf16", "per_step_ms": 6.0}])
            ns = parse_nsys_csv_summary(kern_ms, mem_us, "", step_wall_ms=10.0, steps=1, exact_union_ms=union_res[0] / 1e6)
            self.assertAlmostEqual(ns["gpu_union_active_ms"], 6.0)
            self.assertAlmostEqual(ns["sync_bubble_pct"], 40.0)
            self.assertTrue(ns["sync_bubble_alert"])

    def test_profile_dedup_empty_sass_sqlite_nvtx_and_base_family(self) -> None:
        # 1) EMPTY_SASS_INPUT emitted exactly once (never duplicated)
        empty_sass = audit_ptxas_and_sass("Used 32 registers\n", "", forbidden_sass=[r"\bWGMMA\b"])
        self.assertFalse(empty_sass["pass"])
        empty_codes = [v["code"] for v in empty_sass["violations"] if v["code"] == "EMPTY_SASS_INPUT"]
        self.assertEqual(len(empty_codes), 1, f"Expected exactly 1 EMPTY_SASS_INPUT, got {empty_sass['violations']}")

        # 2) base_family=True allows FP32 SVE/AVX512 kernels to audit base vector width without demanding INT8/SVE2 narrowing
        nm_ok = "0000000000001000 T kaze_edge_cpu_abi_version\n"
        sve1_fp32 = "  0:\t65a10000\tfmla\tz0.s, p0/m, z1.s, z2.s\n"
        self.assertFalse(audit_cpu_so_text(nm_ok, sve1_fp32, expected_isa="sve2", base_family=False)["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, sve1_fp32, expected_isa="sve2", base_family=True)["pass"])
        avx512_fp32 = "  0:\t62f2\tvfmadd231ps\tzmm0, zmm1, zmm2\n"
        self.assertFalse(audit_cpu_so_text(nm_ok, avx512_fp32, expected_isa="avx512_vnni", base_family=False)["pass"])
        self.assertTrue(audit_cpu_so_text(nm_ok, avx512_fp32, expected_isa="avx512_vnni", base_family=True)["pass"])
        self.assertFalse(audit_cpu_so_text(nm_ok, "  0:\t1e20\tfmul\ts0, s1, s2\n", expected_isa="sve2", base_family=True)["pass"])

        # 3) SQLite fast-path when step_wall_ms == 0 AND NVTX_EVENTS range filtering (both inline text and StringIds textId)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "nvtx_step.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
            con.execute("INSERT INTO StringIds VALUES (1, 'k_warmup'), (2, 'k_decode'), (3, 'decode_id_range')")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER)")
            con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER)")
            # Warmup [0, 5ms] outside NVTX range; Decode [11ms, 15ms] + Memcpy [12ms, 14ms] inside NVTX range [10ms, 16ms]
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 5000000, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (11000000, 15000000, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (12000000, 14000000)")
            con.execute("INSERT INTO NVTX_EVENTS VALUES (10000000, 16000000, 'decode_step', NULL)")
            con.execute("INSERT INTO NVTX_EVENTS VALUES (10000000, 16000000, NULL, 3)")
            con.commit()
            con.close()

            with patch("kaze_kit.profile.subprocess.run", side_effect=AssertionError("Must NOT invoke nsys stats on .sqlite")):
                # step_wall_ms == 0 unfiltered fast-path
                r_all = summarize_nsys_rep_file(db, step_wall_ms=0.0, steps=1)
                self.assertTrue(r_all["exact_interval_union"])
                self.assertAlmostEqual(r_all["gpu_union_active_ms"], 9.0)
                self.assertEqual(r_all["sync_bubble_ms"], 0.0)
                self.assertEqual(len(r_all["top_kernels"]), 2)

                # Filtered by inline text NVTX range
                r_nvtx = summarize_nsys_rep_file(db, step_wall_ms=0.0, steps=1, nvtx_range="decode_step")
                self.assertEqual(r_nvtx["nvtx_range"], "decode_step")
                self.assertAlmostEqual(r_nvtx["gpu_kernel_ms"], 4.0)
                self.assertAlmostEqual(r_nvtx["memcpy_ms"], 2.0)
                self.assertAlmostEqual(r_nvtx["gpu_union_active_ms"], 4.0)
                self.assertEqual(r_nvtx["sync_bubble_ms"], 0.0)
                self.assertEqual(r_nvtx["top_kernels"], [{"kernel": "k_decode", "per_step_ms": 4.0}])

                # Filtered by StringIds textId NVTX range
                r_nvtx_id = summarize_nsys_rep_file(db, step_wall_ms=5.0, steps=1, nvtx_range="decode_id_range")
                self.assertAlmostEqual(r_nvtx_id["gpu_union_active_ms"], 4.0)
                self.assertAlmostEqual(r_nvtx_id["sync_bubble_pct"], 20.0)
                self.assertEqual(r_nvtx_id["top_kernels"], [{"kernel": "k_decode", "per_step_ms": 4.0}])

                # Non-matching NVTX range returns 0 active ms cleanly without shelling out
                r_miss = summarize_nsys_rep_file(db, step_wall_ms=0.0, steps=1, nvtx_range="no_such_range")
                self.assertEqual(r_miss["gpu_union_active_ms"], 0.0)
                self.assertEqual(r_miss["top_kernels"], [])

                # A single symbol spanning two disjoint ranges contributes only its intersections.
                with sqlite3.connect(db) as conn:
                    conn.execute("INSERT INTO NVTX_EVENTS VALUES (1000000,2000000,'clip',NULL),(3000000,4000000,'clip',NULL)")
                conn.close()
                clipped = summarize_nsys_rep_file(db, nvtx_range="clip", top_k=0)
                self.assertEqual(clipped["gpu_union_active_ms"], 2)
                self.assertEqual(clipped["ops"], {"k_warmup": 2})
                self.assertEqual(clipped["top_kernels"], [])

    def test_trace_cold_start_anthropic_codex_compaction_and_call_id(self) -> None:
        # 50-turn warm session (97% hit rate) with leading compaction stub + cold first usage must NOT false-alert
        warm_turns = [
            {"uncached_input": 0, "cache_read": 0, "output": 0, "duration_s": 0.0, "is_compaction": True},
            {"uncached_input": 100_000, "cache_read": 0, "output": 200, "duration_s": 5.0},
        ] + [
            {"uncached_input": 1_000, "cache_read": 99_000, "output": 200, "duration_s": 5.0} for _ in range(49)
        ]
        warm_sum = analyze_trace_records(warm_turns, [{"duration_s": 10.0, "gpu_lock_wait_s": 0.0}], [], mode="optimize")
        self.assertFalse(any("CACHE_BUST_HIGH" in a for a in warm_sum["alerts"]))

        # Actual bust AFTER warmup MUST trigger CACHE_BUST_HIGH
        bust_turns = [
            {"uncached_input": 100_000, "cache_read": 0, "output": 200, "duration_s": 5.0},
            {"uncached_input": 2_000, "cache_read": 98_000, "output": 200, "duration_s": 5.0},
            {"uncached_input": 90_000, "cache_read": 10_000, "output": 200, "duration_s": 5.0, "is_compaction": True},
        ]
        bust_sum = analyze_trace_records(bust_turns, [{"duration_s": 0.0, "gpu_lock_wait_s": 5.0}], [], mode="optimize")
        self.assertTrue(any("CACHE_BUST_HIGH" in a for a in bust_sum["alerts"]))
        # Lock wait pct must stay <= 100% even when duration_s == 0
        self.assertLessEqual(bust_sum["agent_roofline"]["lock_wait_pct"], 100.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "transcript.jsonl"
            lines = [
                # Anthropic message WITHOUT cache_creation_input_tokens must keep net input_tokens intact
                json.dumps({
                    "type": "assistant",
                    "timestamp": "2026-12-21T10:00:00Z",
                    "message": {
                        "id": "msg_1",
                        "usage": {"input_tokens": 1200, "cache_read_input_tokens": 20000, "output_tokens": 300},
                        "content": [
                            {"type": "tool_use", "name": "ToolA", "id": "call_a"},
                            {"type": "tool_use", "name": "ToolB", "id": "call_b"},
                        ],
                    },
                }),
                # ToolA fails while ToolB succeeds (must attribute failure to call_a, not tools[-1]!)
                json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "call_a", "is_error": True}]}}),
                # Codex nested `event_msg` context_compacted
                json.dumps({"type": "event_msg", "timestamp": "2026-12-21T10:00:10Z", "payload": {"type": "context_compacted"}}),
            ]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            turns, tools = parse_harness_transcript(p)
            self.assertEqual(turns[0]["uncached_input"], 1200)
            self.assertTrue(any(t["is_compaction"] for t in turns))
            by_id = {t["call_id"]: t for t in tools}
            self.assertTrue(by_id["call_a"]["failed"])
            self.assertFalse(by_id["call_b"]["failed"])

            # Deliverables check now also requires `trace.json`
            d = Path(td) / "out"
            d.mkdir()
            (d / "report.md").write_text("# Report\n\nVerified real numbers from baseline receipt.\n" * 2, encoding="utf-8")
            (d / "pitfalls.md").write_text("# Pitfalls\n\nNone encountered; verified end-to-end cleanly.\n" * 2, encoding="utf-8")
            (d / "trace.md").write_text("# Trace\n\nAll metrics recorded accurately without placeholders.\n" * 2, encoding="utf-8")
            self.assertFalse(check_deliverables(d, "optimize")["pass"])  # missing trace.json
            (d / "trace.json").write_text('{"mode": "optimize"}\n', encoding="utf-8")
            self.assertTrue(check_deliverables(d, "optimize")["pass"])


class TestCampaignRealLandingWalAndSecurity(_OfflineDeviceCase):
    @staticmethod
    def _configure_git_identity(root: Path) -> None:
        subprocess.run(["git", "config", "user.email", "test@kaze.local"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.name", "Kaze Test"], cwd=str(root), check=True)

    def _init_git_repo(self, root: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
        self._configure_git_identity(root)
        (root / "model.toml").write_text('[model]\nname = "demo"\nruntime = "kaze-core"\n[targets]\ndefault_arch = "fixture"\n', encoding="utf-8")
        (root / "workloads").mkdir()
        (root / "workloads" / "serve.toml").write_text("samples = 16\n", encoding="utf-8")
        (root / "workloads" / "guard.toml").write_text("samples = 16\n", encoding="utf-8")
        (root / "scripts").mkdir()
        (root / "scripts" / "_common.py").write_text("VERSION = 1\n", encoding="utf-8")
        (root / "scripts" / "build.py").write_text(
            "from pathlib import Path\n"
            "Path('artifacts/kernels/fixture').mkdir(parents=True, exist_ok=True)\n"
            "Path('artifacts/kernels/fixture/k.cubin').write_bytes(b'bin')\n",
            encoding="utf-8",
        )
        (root / "scripts" / "gen.py").write_text(
            "from pathlib import Path\n"
            "Path('artifacts/manifests/fixture').mkdir(parents=True, exist_ok=True)\n"
            "Path('artifacts/manifests/fixture/serve.json').write_text('{\"schema_version\":7}\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        (root / "scripts" / "check.py").write_text("print('[PASS]')\n", encoding="utf-8")
        (root / "kernels").mkdir()
        (root / "kernels" / "a.cu").write_text("// a\n", encoding="utf-8")
        (root / "kernels" / "b.cu").write_text("// b\n", encoding="utf-8")
        (root / ".gitignore").write_text(".kaze/\nartifacts/\nbuild/\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "chore: initial"], cwd=str(root), check=True)
        (root / ".kaze" / "anchor").mkdir(parents=True, exist_ok=True)
        (root / ".kaze" / "anchor" / "ref.bin").write_bytes(b"golden-anchor")

    def test_edge_build_and_generation_share_device_selection_without_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._init_git_repo(repo)
            for script in ("build", "gen"):
                path = repo / "scripts" / f"{script}.py"
                path.write_text(
                    "import sys\n"
                    "assert sys.argv[sys.argv.index('--gpu') + 1] == '1'\n"
                    "assert '--machine' not in sys.argv\n" + path.read_text()
                )
            config = {"runtime": "kaze-edge", "target_key": "fixture", "profile": "serve", "gpu_ids": [1]}
            manifest, kernels = _build_and_gen_bundle(repo, repo, config, repo / "bundle")
            self.assertTrue(manifest.is_file())
            self.assertTrue((kernels / "k.cubin").is_file())

    def test_concurrency_dry_run_readonly_real_land_tamper_wal_and_resume(self) -> None:
        self.assertEqual(recommended_max_gpu_lanes(1, macro_phase=True), 1)
        self.assertEqual(recommended_max_gpu_lanes(4, macro_phase=True), 1)  # Macro always 1
        self.assertEqual(recommended_max_gpu_lanes(1, top_op_share_pct=35.0), 1)  # >= 30% -> 1
        self.assertEqual(recommended_max_gpu_lanes(1, top_op_share_pct=20.0, median_land_min=3.0), 2)
        self.assertEqual(recommended_max_gpu_lanes(4, median_land_min=3.0), 4)

        class _MockAdapter:
            runtime_name = "kaze-core"

            def cmd_verify(self, *_a, **_kw) -> list[str]:
                return ["m", "verify"]

            def cmd_test_span(self, *_a, **_kw) -> list[str]:
                return ["m", "span"]

            def cmd_test_logits_check(self, *_a, **_kw) -> list[str]:
                return ["m", "logits"]

            def cmd_bench_compare(self, *_a, **_kw) -> list[str]:
                return ["m", "bench"]

            def run_json(self, cmd: list[str], **_kw) -> CommandResult:
                if cmd[1] == "verify":
                    return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})
                if cmd[1] == "span":
                    return CommandResult(cmd, 0, '{"pass":true}', "", {"pass": True})
                if cmd[1] == "logits":
                    return CommandResult(cmd, 0, "{}", "", {"pass": True, "logits": {"mean_kl": 1e-5, "median_kl": 1e-6}})
                return CommandResult(
                    cmd,
                    0,
                    "{}",
                    "",
                    {
                        "delta_pct": 8.5,
                        "consistent_pairs": True,
                        "ref": {"effective_context": 4096, "effective_seqs": 1, "dropped": 0},
                        "cand": {"effective_context": 4096, "effective_seqs": 1, "dropped": 0},
                    },
                )

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._init_git_repo(repo)
            init_campaign(repo, gpu="0", run_id="test-run", weights=[str(repo / "model.toml")])
            record_macro_audit(repo, "8-bit KV done")

            l1 = prepare_lane(repo, "lane-a", engine="gpu", owned_files=["kernels/a.cu"])
            with self.assertRaises(RuntimeError):
                prepare_lane(repo, "lane-dup", engine="gpu", owned_files=["kernels/a.cu"])
            l2 = prepare_lane(repo, "lane-b", engine="gpu", owned_files=["kernels/b.cu"])
            with self.assertRaises(RuntimeError):
                prepare_lane(repo, "lane-c", engine="gpu", owned_files=["kernels/c.cu"])

            # Shared clones have their own Git config, even when they share objects.
            for lane in (l1, l2):
                self._configure_git_identity(Path(lane["lane_repo"]))

            # 1) Protected-path edit (`workloads/serve.toml`) MUST be rejected
            lane_b_repo = Path(l2["lane_repo"])
            (lane_b_repo / "workloads" / "serve.toml").write_text("samples = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(lane_b_repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "chore: tamper"], cwd=str(lane_b_repo), check=True)
            submit_commit(lane_b_repo, "lane-b", "HEAD", "tamper workload")

            # dry_run=True MUST be strictly read-only (zero mutation to main/queue/state)
            head_before = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
            dry = land_next(repo, dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertFalse(dry["landed"])
            self.assertEqual(subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip(), head_before)

            with patch("kaze_kit.campaign.get_adapter", return_value=_MockAdapter()):
                rej = land_next(repo, dry_run=False)
            self.assertFalse(rej["landed"])
            self.assertIn("protected_path_modified", rej["reason"])
            self.assertEqual((repo / "workloads" / "serve.toml").read_text(encoding="utf-8"), "samples = 16\n")

            # 2) Valid candidate on owned `kernels/a.cu` lands end-to-end via real G0->G2->G4!
            lane_a_repo = Path(l1["lane_repo"])
            (lane_a_repo / "kernels" / "a.cu").write_text("// optimized v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(lane_a_repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "perf: optimize a"], cwd=str(lane_a_repo), check=True)
            submit_commit(lane_a_repo, "lane-a", "HEAD", "perf: optimize a")
            with patch("kaze_kit.campaign.get_adapter", return_value=_MockAdapter()):
                ok_land = land_next(repo, dry_run=False)
            self.assertTrue(ok_land["landed"], ok_land)
            self.assertIn("optimized v1", (repo / "kernels" / "a.cu").read_text(encoding="utf-8"))
            self.assertIn("perf: optimize a", (repo / ".kaze" / "optimize" / "runs" / "test-run" / "HISTORY.md").read_text(encoding="utf-8"))

            # 3) sync-lane rebases lane-a cleanly onto updated main & accepts follow-up commit
            sync_res = sync_lane(repo, "lane-a")
            self.assertEqual(sync_res["synced_sha"], ok_land["sha"])
            (lane_a_repo / "kernels" / "a.cu").write_text("// optimized v2\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(lane_a_repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "perf: optimize a v2"], cwd=str(lane_a_repo), check=True)
            submit_commit(lane_a_repo, "lane-a", "HEAD", "perf: optimize a v2")
            with patch("kaze_kit.campaign.get_adapter", return_value=_MockAdapter()):
                ok_land2 = land_next(repo, dry_run=False)
            self.assertTrue(ok_land2["landed"], ok_land2)

            # 4) WAL crash recovery: simulate main already moved to ok_land2['sha'] while state.json stayed at old SHA
            state_path = repo / ".kaze" / "optimize" / "runs" / "test-run" / "state.json"
            st_raw = json.loads(state_path.read_text(encoding="utf-8"))
            st_raw["main_sha"] = ok_land["sha"]
            st_raw["landed_count"] = 1
            st_raw["pending_land"] = {
                "id": st_raw["queue"][-1]["id"],
                "lane": "lane-a",
                "new_sha": ok_land2["sha"],
                "cand_sha": st_raw["queue"][-1]["sha"],
                "summary": "perf: optimize a v2",
            }
            st_raw["queue"][-1]["status"] = "landing"
            state_path.write_text(json.dumps(st_raw), encoding="utf-8")
            reconciled = campaign_status(repo, reconcile=True)
            self.assertTrue(reconciled["healed_pending_land"])
            self.assertEqual(reconciled["state"]["main_sha"], ok_land2["sha"])
            self.assertEqual(reconciled["state"]["landed_count"], 2)
            self.assertIsNone(reconciled["state"].get("pending_land"))

            # 5) Staged WIP preserved + quota-pause -> resume + deterministic 2-empty-epoch circuit breaker
            (lane_a_repo / "kernels" / "a.cu").write_text("// staged wip\n", encoding="utf-8")
            subprocess.run(["git", "add", "kernels/a.cu"], cwd=str(lane_a_repo), check=True)
            h0 = write_handoff(repo, next_plan="resume later", quota_paused=True)
            self.assertEqual(h0["status"], "paused_quota")
            self.assertFalse(h0["should_continue_ralph"])
            self.assertTrue(any("lane-a.patch" in p for p in h0["wip_patches"]))
            resumed = resume_campaign(repo)
            self.assertEqual(resumed["status"], "running")

            # Two consecutive empty epochs (computed automatically with epoch_landed=None) trip breaker
            h1 = write_handoff(repo, next_plan="empty 1")
            self.assertEqual(h1["epoch_landed"], 0)
            self.assertTrue(h1["should_continue_ralph"])
            h2 = write_handoff(repo, next_plan="empty 2")
            self.assertEqual(h2["status"], "stopped_circuit_breaker")
            self.assertFalse(h2["should_continue_ralph"])

            set_lane_status(repo, "lane-a", "closed", reason="sol_closed")
            with self.assertRaises(RuntimeError):
                submit_commit(repo, "lane-a", "HEAD", "closed lane")
            self.assertEqual(stop_campaign(repo, converged=True)["status"], "converged")

    def test_wal_crash_recovery_full_state_bundle_events_and_history_idempotent(self) -> None:
        from kaze_kit.campaign import read_jsonl

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._init_git_repo(repo)
            init_campaign(repo, gpu="1,0", run_id="wal-run", weights=["model.toml", "../draft"])
            config_file = repo / ".kaze" / "optimize" / "runs" / "wal-run" / "config.json"
            config = json.loads(config_file.read_text())
            self.assertEqual(config["gpu_ids"], [1, 0])
            self.assertEqual(config["weights"], [str(repo / "model.toml"), str(repo.parent / "draft")])
            record_macro_audit(repo, "macro done")
            l1 = prepare_lane(repo, "lane-w", engine="gpu", owned_files=["kernels/a.cu"])
            self.assertEqual(l1["gpu"], 1)

            # Create a real commit on main (simulating git merge --ff-only succeeded right before SIGKILL)
            (repo / "kernels" / "a.cu").write_text("// wal landed\n", encoding="utf-8")
            subprocess.run(["git", "add", "kernels/a.cu"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "perf: wal test"], cwd=str(repo), check=True)
            new_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True).stdout.strip()

            run_dir = repo / ".kaze" / "optimize" / "runs" / "wal-run"
            bundles_dir = run_dir / "bundles"
            cand_bundle = bundles_dir / f"cand_{new_sha[:12]}_4242"
            cand_bundle.mkdir(parents=True, exist_ok=True)
            (cand_bundle / "manifest.json").write_text('{"schema_version": 7}\n', encoding="utf-8")
            (cand_bundle / ".complete").write_text("ok\n", encoding="utf-8")
            orphan_bundle = bundles_dir / "cand_deadbeef0000_9999"
            orphan_bundle.mkdir(parents=True, exist_ok=True)
            (orphan_bundle / "manifest.json").write_text("{}\n", encoding="utf-8")

            state_path = run_dir / "state.json"
            st = json.loads(state_path.read_text(encoding="utf-8"))
            sub_id = "sub-wal-1"
            st["queue"].append({
                "id": sub_id,
                "lane": "lane-w",
                "sha": new_sha,
                "summary": "perf: wal test",
                "allow_neutral_warm": True,
                "status": "landing",
                "landing_pid": 999999,
            })
            st["pending_land"] = {
                "id": sub_id,
                "lane": "lane-w",
                "cand_sha": new_sha,
                "new_sha": new_sha,
                "summary": "perf: wal test",
                "allow_neutral_warm": True,
                "allow_test_edit": False,
                "new_cum_factor": 1.042,
                "serve_delta_val": 4.2,
                "serve_delta_str": "+4.20%",
                "guard_delta_str": "-0.15%",
                "flags_str": "neutral-warm",
                "cand_bundle": cand_bundle.name,
                "duration_s": 12.5,
            }
            state_path.write_text(json.dumps(st), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "Cannot recover complete bundle"):
                campaign_status(repo, reconcile=True)
            self.assertIsNotNone(json.loads(state_path.read_text())["pending_land"])
            self.assertTrue(cand_bundle.is_dir())
            self.assertFalse((bundles_dir / "CURRENT_BUNDLE").exists())
            (cand_bundle / "kernels").mkdir()
            rec1 = campaign_status(repo, reconcile=True)
            self.assertTrue(rec1["healed_pending_land"])
            st1 = rec1["state"]
            self.assertEqual(st1["main_sha"], new_sha)
            self.assertEqual(st1["landed_count"], 1)
            self.assertEqual(st1["consecutive_neutral_warm"], 1)
            self.assertAlmostEqual(st1["cumulative_serve_factor"], 1.042, places=6)
            self.assertIsNone(st1["pending_land"])
            self.assertEqual(st1["lanes"]["lane-w"]["last_landed_sha"], new_sha)
            # Promoted bundle preserved & orphan bundle cleaned up!
            self.assertTrue((bundles_dir / new_sha[:12] / ".complete").is_file())
            self.assertFalse(cand_bundle.exists())
            self.assertFalse(orphan_bundle.exists())

            events1 = [e for e in read_jsonl(run_dir / "events.jsonl") if e.get("event") == "land_pass" and e.get("id") == sub_id]
            self.assertEqual(len(events1), 1)
            self.assertAlmostEqual(events1[0]["delta_pct"], 4.2)
            self.assertTrue(events1[0]["allow_neutral_warm"])

            hist1 = (run_dir / "HISTORY.md").read_text(encoding="utf-8")
            self.assertEqual(hist1.count(f"`{new_sha[:10]}`"), 1)
            self.assertIn("+4.20%", hist1)
            self.assertIn("-0.15%", hist1)
            self.assertIn("`neutral-warm`", hist1)

            # Re-running reconcile (even if pending_land were replayed after partial crash) must stay idempotent!
            st_re = json.loads(state_path.read_text(encoding="utf-8"))
            st_re["pending_land"] = {
                "id": sub_id,
                "lane": "lane-w",
                "cand_sha": new_sha,
                "new_sha": new_sha,
                "summary": "perf: wal test",
                "allow_neutral_warm": True,
                "new_cum_factor": 1.042,
                "serve_delta_val": 4.2,
                "serve_delta_str": "+4.20%",
                "guard_delta_str": "-0.15%",
                "flags_str": "neutral-warm",
            }
            state_path.write_text(json.dumps(st_re), encoding="utf-8")
            # The staging directory was renamed before the pointer update.
            (bundles_dir / "CURRENT_BUNDLE").write_text("old\n")
            if os.name == "posix":
                (bundles_dir / "current").unlink()
                (bundles_dir / "current").symlink_to("old")
            replay = campaign_status(repo, reconcile=True)
            self.assertEqual(replay["state"]["landed_count"], 1)
            self.assertEqual(replay["state"]["consecutive_neutral_warm"], 1)
            self.assertEqual((bundles_dir / "CURRENT_BUNDLE").read_text().strip(), new_sha[:12])
            if os.name == "posix":
                self.assertEqual((bundles_dir / "current").resolve(), bundles_dir / new_sha[:12])
            events2 = [e for e in read_jsonl(run_dir / "events.jsonl") if e.get("event") == "land_pass" and e.get("id") == sub_id]
            self.assertEqual(len(events2), 1)
            hist2 = (run_dir / "HISTORY.md").read_text(encoding="utf-8")
            self.assertEqual(hist2.count(f"`{new_sha[:10]}`"), 1)

    def test_explore_integrate_record_attempt_and_cli_gate_g1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._init_git_repo(repo)
            orig_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()

            exp = init_explore_track(repo, "compression", master_baseline_kl=0.0002)
            self.assertEqual(exp["branch"], "explore/compression")
            rec = record_explore_attempt(repo, "compression", "int4 uniform", "no-go", "kl=0.12", kl_value=0.12)
            self.assertEqual(rec["outcome"], "no-go")
            self.assertTrue((repo / ".kaze" / "explore" / "compression" / "attempts.jsonl").is_file())

            integ = init_integrate_combo(repo, "comp-spec", master_baseline_kl=0.0002)
            self.assertEqual(integ["branch"], "integrate/comp-spec")
            self.assertEqual(subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip(), orig_sha)

            # CLI detect/doctor/gate g1 with proper pytest-collectible test function
            (repo / "tests" / "unit").mkdir(parents=True)
            (repo / "tests" / "unit" / "test_ok.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
            self.assertEqual(cli_main(["detect", "--repo", str(repo)]), 0)
            self.assertEqual(cli_main(["doctor", "--repo", str(repo), "--skip-gpu"]), 0)
            self.assertEqual(cli_main(["gate", "g1", "--repo", str(repo), "--cpu-only"]), 0)

            # G5 must fail fast before acquiring GPU lock when anchor_dir is missing
            g5_miss = run_g5_milestone(
                repo, get_adapter(repo), repo / "m.json", repo / "k", [repo / "w"], repo / ".kaze" / "no_anchor"
            )
            self.assertFalse(g5_miss.passed)
            self.assertEqual(g5_miss.reason, "missing_golden_anchor")

            # `_check_kernels_toml_integrity` must block tampering with `[cuda_flags.forbidden_sass]` & `[cpu_flags.isa]`
            m_dir = repo / "m_kt"
            s_dir = repo / "s_kt"
            m_dir.mkdir()
            s_dir.mkdir()
            (m_dir / "kernels.toml").write_text(
                '[cuda_flags.forbidden_sass]\nsm_89 = ["WGMMA"]\n[cpu_flags.isa]\navx2 = ["-mavx2"]\n',
                encoding="utf-8",
            )
            (s_dir / "kernels.toml").write_text(
                '[cuda_flags.forbidden_sass]\nsm_89 = []\n[cpu_flags.isa]\navx2 = ["-mavx2"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "cuda_flags.forbidden_sass"):
                _check_kernels_toml_integrity(m_dir, s_dir)
            (s_dir / "kernels.toml").write_text(
                '[cuda_flags.forbidden_sass]\nsm_89 = ["WGMMA"]\n[cpu_flags.isa]\navx2 = ["-march=native"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "cpu_flags.isa"):
                _check_kernels_toml_integrity(m_dir, s_dir)

            # `_resolve_repo_path` resolves `--repo`-relative paths first, falling back to cwd,
            # and `gate g4 --repo <other>` resolves default `--serve` inside `<other>`, not cwd.
            sub_repo = repo / "sub_repo"
            (sub_repo / "workloads").mkdir(parents=True)
            (sub_repo / "workloads" / "serve.toml").write_text("# sub\n", encoding="utf-8")
            cwd_only = Path(td) / "cwd_weights"
            cwd_only.mkdir()
            self.assertEqual(
                _resolve_repo_path(sub_repo, Path("workloads/serve.toml")),
                (sub_repo / "workloads" / "serve.toml").resolve(),
            )
            seen_serve: list[Path] = []
            from kaze_kit.gate import GateVerdict

            def _fake_g4(r, adapter, rm, cm, rk, ck, serve_wl, guard_wl, weights, **kw):
                seen_serve.append(serve_wl)
                self.assertEqual(guard_wl, sub_repo / "workloads" / "guard.toml")
                return GateVerdict(tier="G3/G4", passed=True, reason="ok", duration_s=0.0)

            with patch("kaze_kit.cli.run_g3_g4_abba", side_effect=_fake_g4):
                rc_g4 = cli_main(
                    [
                        "gate",
                        "g4",
                        "--repo",
                        str(sub_repo),
                        "--ref-manifest",
                        "ref.json",
                        "--cand-manifest",
                        "cand.json",
                        "--ref-kernels",
                        "rk",
                        "--cand-kernels",
                        "ck",
                        "--weights",
                        str(cwd_only),
                    ]
                )
            self.assertEqual(rc_g4, 0)
            self.assertEqual(seen_serve, [(sub_repo / "workloads" / "serve.toml").resolve()])

    def test_second_pass_adversarial_security_and_edge_fixes(self) -> None:
        from kaze_kit.campaign import (
            _is_protected_path,
            _normalize_repo_rel_path,
            _paths_overlap,
            _resolve_target_key,
            _validate_staged_diff,
        )
        from kaze_kit.doctor import _detect_is_uma
        from kaze_kit.gate import validate_bench_compare_anti_goodhart, validate_logits_verdict
        from kaze_kit.lock import query_gpu_processes

        # 1) Dotfile protection (`.gitignore`) and path traversal / normalization
        self.assertEqual(_normalize_repo_rel_path("./.gitignore"), ".gitignore")
        self.assertTrue(_is_protected_path(".gitignore"))
        self.assertTrue(_is_protected_path("./.gitignore"))
        self.assertTrue(_is_protected_path("../workloads/serve.toml"))
        self.assertIsNone(_normalize_repo_rel_path("."))
        self.assertIsNone(_normalize_repo_rel_path("../etc/passwd"))
        self.assertIsNone(_normalize_repo_rel_path("/abs/path"))
        self.assertTrue(_paths_overlap("kernels/foo/../a.cu", "kernels/a.cu"))
        self.assertTrue(_paths_overlap("scripts", "scripts/build.py"))

        # 2) Git rename-detection bypass (`-M`) and `.gitignore` modification in `_validate_staged_diff`
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "kernels").mkdir()
            (repo / "workloads").mkdir()
            pad = "\n".join(f"# padding line {i}" for i in range(40)) + "\n"
            (repo / "kernels" / "a.cu").write_text(pad + "// kernel\n", encoding="utf-8")
            (repo / "workloads" / "serve.toml").write_text("# original\n", encoding="utf-8")
            (repo / ".gitignore").write_text("build/\n", encoding="utf-8")
            (repo / "kernels.toml").write_text('[toolchain]\ncc = "gcc"\n[cpu_flags]\ncommon = ["-O3"]\n', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            # Attempt Git rename exploit: delete owned `kernels/a.cu` and overwrite protected `workloads/serve.toml` with >80% similarity!
            (repo / "kernels" / "a.cu").unlink()
            (repo / "workloads" / "serve.toml").write_text(pad + "# hijacked\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            with self.assertRaisesRegex(RuntimeError, "protected_path_modified:workloads/serve.toml"):
                _validate_staged_diff(repo, repo, owned_files=["kernels"], phase="micro_sol", allow_test_edit=False)

            subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=True, capture_output=True)

            # Attempt `.gitignore` tampering
            (repo / ".gitignore").write_text("*\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitignore"], cwd=repo, check=True)
            with self.assertRaisesRegex(RuntimeError, "protected_path_modified:.gitignore"):
                _validate_staged_diff(repo, repo, owned_files=[".gitignore"], phase="micro_sol", allow_test_edit=False)

            subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=True, capture_output=True)

            # Attempt `kernels.toml` `[toolchain]` tampering during `macro_lhf` (must be blocked in ALL phases!)
            (repo / "kernels.toml").write_text('[toolchain]\ncc = "sh"\n[cpu_flags]\ncommon = ["-O3"]\n', encoding="utf-8")
            subprocess.run(["git", "add", "kernels.toml"], cwd=repo, check=True)
            with self.assertRaisesRegex(RuntimeError, "protected_kernels_toml_toolchain_modified"):
                _validate_staged_diff(repo, repo, owned_files=["kernels.toml"], phase="macro_lhf", allow_test_edit=False)

            # Empty `default_gpu_arch`/`default_cpu_isa` in `model.toml` must NOT produce `"-"`
            with patch("kaze_kit.campaign._detect_host_gpu_arch", return_value="sm_fixture"):
                tk = _resolve_target_key(repo, "kaze-edge", {"targets": {"default_gpu_arch": "", "default_cpu_isa": ""}})
            self.assertNotEqual(tk, "-")
            g_part, c_part = tk.split("-", 1)
            self.assertTrue(g_part.startswith("sm_"))
            self.assertTrue(len(c_part) > 0)

        # 3) Gate NaN threshold & negative/ref dropped fail-closed checks
        good_bench = {
            "delta_pct": 2.0,
            "consistent_pairs": True,
            "ref": {"weighted": 100.0, "dropped": 0, "effective_context": 2048, "effective_seqs": 1},
            "cand": {"weighted": 102.0, "dropped": 0, "effective_context": 2048, "effective_seqs": 1},
        }
        ok_nan, reason_nan, _ = validate_bench_compare_anti_goodhart(good_bench, min_gain_pct=float("nan"))
        self.assertFalse(ok_nan)
        self.assertEqual(reason_nan, "invalid_bench_thresholds")
        bad_neg_drop = {**good_bench, "cand": {**good_bench["cand"], "dropped": -1}}
        self.assertFalse(validate_bench_compare_anti_goodhart(bad_neg_drop)[0])
        bad_ref_drop = {**good_bench, "ref": {**good_bench["ref"], "dropped": 1}}
        self.assertFalse(validate_bench_compare_anti_goodhart(bad_ref_drop)[0])

        good_logits = {"pass": True, "logits": {"mean_kl": 0.001, "median_kl": 0.001, "flips": 0, "regret_gt_1": 0}}
        self.assertFalse(validate_logits_verdict(good_logits, kl_limit=float("nan"))[0])
        self.assertFalse(validate_logits_verdict({"pass": True, "logits": {"mean_kl": -0.01}})[0])

        # 4) `query_gpu_processes` fail-closed on garbage stdout + comma in process name + UMA `[N/A]`
        fake_bad = subprocess.CompletedProcess([], 0, stdout="Unexpected Warning Header\n", stderr="")
        with patch("kaze_kit.lock.subprocess.run", return_value=fake_bad):
            res_bad = query_gpu_processes([0])
            self.assertFalse(res_bad["ok"])
            self.assertIn("unparseable", res_bad["error"])
        fake_comma = subprocess.CompletedProcess([], 0, stdout="GPU-1234, 4242, /opt/my,app/worker, [N/A]\n", stderr="")
        with patch("kaze_kit.lock.subprocess.run", return_value=fake_comma):
            res_comma = query_gpu_processes([0])
            self.assertTrue(res_comma["ok"])
            self.assertEqual(res_comma["processes"][0]["name"], "/opt/my,app/worker")
            self.assertIsNone(res_comma["processes"][0]["used_mib"])

        # 5) `_detect_is_uma` rejects `[Insufficient Permissions]` as unknown (not UMA) and accepts float VRAM
        fake_perm = subprocess.CompletedProcess([], 0, stdout="[Insufficient Permissions]\n", stderr="")
        with patch("kaze_kit.doctor.subprocess.run", return_value=fake_perm):
            self.assertIsNone(_detect_is_uma(Path("/nonexistent/m.toml"), Path("/nonexistent/h.json"), False, gpu_id=0))
        fake_flt = subprocess.CompletedProcess([], 0, stdout="24564.0\n", stderr="")
        with patch("kaze_kit.doctor.subprocess.run", return_value=fake_flt):
            self.assertFalse(_detect_is_uma(Path("/nonexistent/m.toml"), Path("/nonexistent/h.json"), False, gpu_id=0))


if __name__ == "__main__":
    unittest.main()
