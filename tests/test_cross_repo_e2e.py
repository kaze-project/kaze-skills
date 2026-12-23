"""Pure-CPU cross-repo E2E integration tests across `kaze-edge` x `kaze-edge-template` x `kaze-skills`.

Automatically runs whenever sibling `../kaze-edge` and `../kaze-edge-template` repositories are checked
out alongside `kaze-skills` (and `kaze-edge` binary is built or available in PATH / `KAZE_EDGE_BIN`).
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_REPO = REPO_ROOT.parent / "kaze-edge"
EDGE_TPL = REPO_ROOT.parent / "kaze-edge-template"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kaze_kit.adapters import get_adapter  # noqa: E402
from kaze_kit.doctor import run_doctor  # noqa: E402
from kaze_kit.gate import (  # noqa: E402
    _span_payload_ok,
    _verify_payload_ok,
    validate_bench_compare_anti_goodhart,
    validate_invariants_verdict,
    validate_logits_verdict,
)
from kaze_kit.profile import audit_cpu_so_file  # noqa: E402
from kaze_kit.speculation import validate_edge_workload  # noqa: E402
from kaze_kit.roofline import analyze_roofline, load_hardware_ceilings  # noqa: E402


def _find_kaze_edge_binary() -> Path | None:
    env_b = os.environ.get("KAZE_EDGE_BIN", "").strip()
    if env_b and Path(env_b).is_file():
        return Path(env_b)
    for rel in ("target/release/kaze-edge", "target/debug/kaze-edge"):
        cand = EDGE_REPO / rel
        if cand.is_file():
            return cand
    found = shutil.which("kaze-edge")
    return Path(found) if found else None


class TestCrossRepoTriadIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (EDGE_REPO.is_dir() and EDGE_TPL.is_dir()):
            raise unittest.SkipTest("Sibling kaze-edge and kaze-edge-template repos not present")
        cls.edge_bin = _find_kaze_edge_binary()
        if cls.edge_bin is None:
            raise unittest.SkipTest("Built kaze-edge binary not found (run cargo build in ../kaze-edge)")

    def _run_edge(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.edge_bin), *args],
            cwd=str(cwd or EDGE_REPO),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=60,
        )

    def test_1_contract_parity_doctor_template_and_112b_c_abi(self) -> None:
        proc = self._run_edge(["contract", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        contract = json.loads(proc.stdout)
        self.assertEqual(contract["runtime"], "kaze-edge")
        self.assertEqual(contract["control_plane_version"], 1)
        self.assertEqual(contract["schema_version"], "edge-1")
        self.assertEqual(contract["cpu_abi_version"], 1)
        self.assertEqual(contract["cpu_ctx_bytes"], 112)
        self.assertEqual(contract["hard_constraints"]["byte_pool_min_bytes"], 64 * 1024 * 1024)

        # Verify `kaze_kit.doctor` accepts the live contract output cleanly on kaze-edge-template.
        env_old = os.environ.get("KAZE_EDGE_BIN")
        os.environ["KAZE_EDGE_BIN"] = str(self.edge_bin)
        try:
            doc = run_doctor(EDGE_TPL, gpu="0", skip_gpu=True)
            self.assertTrue(doc["ok"], doc["errors"])
            self.assertTrue(doc["contract"]["compatible"])
        finally:
            if env_old is None:
                os.environ.pop("KAZE_EDGE_BIN", None)
            else:
                os.environ["KAZE_EDGE_BIN"] = env_old

        # Verify template constants & 112B KazeCpuCtx match contract byte-for-byte.
        sys.path.insert(0, str(EDGE_TPL / "scripts"))
        sys.path.insert(0, str(EDGE_TPL / "tests" / "unit"))
        try:
            import _common as tpl_common
            import check as tpl_check
            import harness as tpl_harness

            self.assertEqual(tpl_common.AUTO_SIZE_THRESHOLD_BYTES, contract["hard_constraints"]["byte_pool_min_bytes"])
            self.assertEqual(set(contract["dtypes"]), set(tpl_check.VALID_EDGE1_DTYPES))
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                self.assertEqual(ctypes.sizeof(tpl_harness.KazeCpuCtx), contract["cpu_ctx_bytes"])
        finally:
            sys.path.remove(str(EDGE_TPL / "scripts"))
            sys.path.remove(str(EDGE_TPL / "tests" / "unit"))

    def test_2_template_cpu_abi_verify_positive_negative_and_static_audit(self) -> None:
        if not shutil.which("gcc"):
            self.skipTest("gcc not available")
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            kdir = work / "kernels"
            kdir.mkdir()
            src_c = EDGE_TPL / "kernels" / "cpu" / "example_cpu.c"
            so_with_hdr = kdir / "example_cpu.so"
            so_standalone = work / "example_cpu_standalone.so"

            # Compile WITH real `../kaze-edge/include/kaze_edge_cpu_abi.h` and standalone (proving 0 drift).
            for out_so, inc_flags in (
                (so_with_hdr, [f"-I{EDGE_REPO / 'include'}"]),
                (so_standalone, []),
            ):
                r = subprocess.run(
                    ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", *inc_flags, str(src_c), "-o", str(out_so)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, r.stderr)

            # Audit compiled .so with `kaze_kit.profile.audit_cpu_so_file`.
            if shutil.which("nm") and shutil.which("objdump"):
                for isa in (None, "scalar"):
                    audit = audit_cpu_so_file(so_with_hdr, expected_isa=isa)
                    self.assertTrue(audit["pass"], audit)

            # Build a pure-CPU edge-1 manifest referencing example_cpu.so and verify with `--check-abi --json`.
            import hashlib

            so_sha = hashlib.sha256(so_with_hdr.read_bytes()).hexdigest()
            manifest = {
                "schema_version": "edge-1",
                "model": "cross-repo-cpu-smoke",
                "constants": {"HIDDEN_SIZE": 256},
                "calib": {},
                "arenas": {
                    "host_pinned": {"tier": "host_pinned", "numa": "gpu_local"},
                    "host_mapped": {"tier": "host_mapped", "numa": "gpu_local", "coherent": True},
                },
                "vars": {"tokens": {"max": 16, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 16]}},
                "states": {},
                "buffers": {
                    "cpu_in": {"arena": "host_pinned", "dtype": "f32", "shape": ["tokens", 256], "kind": "input"},
                    "cpu_out": {"arena": "host_pinned", "dtype": "f32", "shape": ["tokens", 256], "kind": "output"},
                    "mb_ready": {"arena": "host_mapped", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0},
                    "mb_done": {"arena": "host_mapped", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0},
                },
                "modules": {"example_cpu": {"target": "cpu_cabi", "source": "example_cpu.so", "sha256": so_sha}},
                "ops": {
                    "example_cpu_scale": {
                        "params": ["in buffer<f32>@host_pinned", "out buffer<f32>@host_pinned"],
                        "impl": {
                            "launches": [{
                                "module": "example_cpu",
                                "entry": "kaze_cpu_example_op",
                                "params": ["bytes<32>"],
                                "args": [{
                                    "pack": {
                                        "size": 32,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "width": 8, "constant": "HIDDEN_SIZE"},
                                            {"at": 24, "f32": 1.0},
                                            {"at": 28, "u32": 0},
                                        ],
                                    }
                                }],
                            }]
                        },
                    },
                    "signal_cpu_ready": {"params": ["out buffer<u64>@host_mapped"], "impl": {"launches": [{"entry": "memop:write_u64", "args": [{"param": 0}, {"u64": 1}]}]}},
                    "wait_cpu_done": {"params": ["in buffer<u64>@host_mapped"], "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]}},
                },
                "workers": {
                    "cpu_worker": {
                        "device": "cpu",
                        "numa": "gpu_local",
                        "watch": {"buf": "mb_ready", "mode": "nonzero_u64", "clear_on_ack": True},
                        "reads": ["cpu_in"],
                        "writes": ["cpu_out"],
                        "op": "example_cpu_scale",
                        "args": [{"buf": "cpu_in"}, {"buf": "cpu_out"}],
                        "signal": {"buf": "mb_done", "mode": "store_release_u64", "value": 1},
                    }
                },
                "programs": {
                    "decode": {
                        "graph": False,
                        "active_workers": ["cpu_worker"],
                        "step": {"tokens_per_seq": 1, "max_seqs": 1},
                        "calls": [
                            {"op": "signal_cpu_ready", "args": [{"buf": "mb_ready"}], "triggers_worker": "cpu_worker"},
                            {"op": "wait_cpu_done", "args": [{"buf": "mb_done"}]},
                        ],
                    }
                },
            }
            m_ok = work / "manifest_ok.json"
            m_ok.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            v_ok = self._run_edge(["verify", str(m_ok), "--kernels", str(kdir), "--check-abi", "--json"])
            self.assertEqual(v_ok.returncode, 0, v_ok.stdout + v_ok.stderr)
            parsed_ok = json.loads(v_ok.stdout)
            self.assertTrue(_verify_payload_ok(parsed_ok), parsed_ok)
            self.assertEqual(parsed_ok["abi_mismatches"], [])

            # Negative ABI test: shrink manifest pack.size to 24 while compiled .so exports __abi_args_size() == 32!
            bad_manifest = json.loads(json.dumps(manifest))
            bad_launch = bad_manifest["ops"]["example_cpu_scale"]["impl"]["launches"][0]
            bad_launch["params"] = ["bytes<24>"]
            bad_launch["args"][0]["pack"]["size"] = 24
            bad_launch["args"][0]["pack"]["fields"] = bad_launch["args"][0]["pack"]["fields"][:3]
            m_bad = work / "manifest_bad_abi.json"
            m_bad.write_text(json.dumps(bad_manifest, indent=2), encoding="utf-8")

            v_bad = self._run_edge(["verify", str(m_bad), "--kernels", str(kdir), "--check-abi", "--json"])
            self.assertEqual(v_bad.returncode, 1, v_bad.stdout + v_bad.stderr)
            parsed_bad = json.loads(v_bad.stdout)
            self.assertFalse(_verify_payload_ok(parsed_bad))
            self.assertGreaterEqual(len(parsed_bad["abi_mismatches"]), 1)
            self.assertEqual(parsed_bad["abi_mismatches"][0]["manifest_bytes"], 24)
            self.assertEqual(parsed_bad["abi_mismatches"][0]["binary_bytes"], 32)

            # Static span diff JSON output fed into `kaze_kit.gate._span_payload_ok`.
            sp = self._run_edge(["test", "span", "--ref", str(m_ok), "--cand", str(m_ok), "--static-only", "--json"])
            self.assertEqual(sp.returncode, 0, sp.stdout + sp.stderr)
            self.assertTrue(_span_payload_ok(json.loads(sp.stdout)))

    def test_3_kew_pack_and_verify_roundtrip_plus_logits_check_cand_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            # 1. Tiny valid safetensors file containing weight `w0` [4] f32.
            w_dir = work / "weights"
            w_dir.mkdir()
            tensor_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            hdr = json.dumps({"w0": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(tensor_bytes)]}}).encode("utf-8")
            (w_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + tensor_bytes)

            m_path = work / "kew_manifest.json"
            m_obj = {
                "schema_version": "edge-1",
                "model": "kew-smoke",
                "constants": {},
                "calib": {},
                "arenas": {
                    "host": {"tier": "host_pinned"},
                },
                "vars": {},
                "states": {},
                "buffers": {
                    "w0": {
                        "arena": "host",
                        "dtype": "f32",
                        "shape": [4],
                        "kind": "weight",
                        "bind": ["w0"],
                    },
                },
                "modules": {"m0": {"target": "cubin", "source": "m0.cubin", "sha256": "0" * 64}},
                "ops": {
                    "read_w": {
                        "params": ["in buffer<f32>@host"],
                        "impl": {
                            "launches": [{
                                "module": "m0",
                                "entry": "k",
                                "grid": [1, 1, 1],
                                "block": [32, 1, 1],
                            }]
                        },
                    }
                },
                "workers": {},
                "programs": {"decode": {"graph": False, "calls": [{"op": "read_w", "args": [{"buf": "w0"}]}]}},
            }
            m_path.write_text(json.dumps(m_obj), encoding="utf-8")

            kew_out = work / "cache.kew"
            pk = self._run_edge([
                "pack",
                "--manifest",
                str(m_path),
                "--weights",
                str(w_dir),
                "--only-tier",
                "host_pinned",
                "--out",
                str(kew_out),
            ])
            self.assertEqual(pk.returncode, 0, pk.stdout + pk.stderr)
            self.assertTrue((kew_out / "index.json").is_file())

            vk = self._run_edge([
                "verify",
                str(m_path),
                "--weights",
                str(w_dir),
                "--kew-cache",
                str(kew_out),
                "--no-protocol",
                "--json",
            ])
            self.assertEqual(vk.returncode, 0, vk.stdout + vk.stderr)
            self.assertTrue(_verify_payload_ok(json.loads(vk.stdout)))

            # Negative `.kew` tamper test: corrupting manifest_sha256 in index.json MUST fail closed.
            idx_path = kew_out / "index.json"
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            idx_obj["manifest_sha256"] = "f" * 64
            idx_path.write_text(json.dumps(idx_obj), encoding="utf-8")
            vk_bad = self._run_edge([
                "verify",
                str(m_path),
                "--weights",
                str(w_dir),
                "--kew-cache",
                str(kew_out),
                "--no-protocol",
                "--json",
            ])
            self.assertEqual(vk_bad.returncode, 1)
            self.assertFalse(_verify_payload_ok(json.loads(vk_bad.stdout)))

            # 2. Pure-CPU `test logits check --ref <dir> --cand-dir <dir> --json` -> `validate_logits_verdict`.
            import hashlib

            ref_dir = work / "ref_logits"
            cand_dir = work / "cand_logits"
            ref_dir.mkdir()
            cand_dir.mkdir()
            logits_raw = struct.pack("<8f", 0.1, 0.2, 5.0, 0.3, -1.0, 0.0, 0.4, 0.2)
            step_sha = hashlib.sha256(logits_raw).hexdigest()
            rec_meta = {
                "format_version": 1,
                "model": "logits-smoke",
                "prompt_tokens": [1, 2],
                "teacher_tokens": [2],
                "vocab_size": 8,
                "dtype": "f32",
                "steps": [
                    {
                        "name": "step_0_logits",
                        "file": "step_0_logits.bin",
                        "bytes": len(logits_raw),
                        "sha256": step_sha,
                        "argmax_token": 2,
                    }
                ],
            }
            for d in (ref_dir, cand_dir):
                (d / "step_0_logits.bin").write_bytes(logits_raw)
                (d / "recording.json").write_text(json.dumps(rec_meta), encoding="utf-8")

            lc = self._run_edge([
                "test",
                "logits",
                "check",
                "--ref",
                str(ref_dir),
                "--cand-dir",
                str(cand_dir),
                "--kl",
                "0.01",
                "--median-kl",
                "0.005",
                "--max-regret-1",
                "0",
                "--json",
            ])
            self.assertEqual(lc.returncode, 0, lc.stdout + lc.stderr)
            ok, reason, summary = validate_logits_verdict(json.loads(lc.stdout), kl_limit=0.01, median_kl_limit=0.005, max_regret_1=0)
            self.assertTrue(ok, reason)
            self.assertEqual(summary["mean_kl"], 0.0)

    def test_4_roofline_and_control_plane_cli_error_json(self) -> None:
        # Verify `--json` error envelope on missing manifest (never empty stdout!)
        err_p = self._run_edge(["verify", "/nonexistent/manifest.json", "--json"])
        self.assertEqual(err_p.returncode, 1)
        err_j = json.loads(err_p.stdout)
        self.assertIs(err_j["pass"], False)
        self.assertGreaterEqual(len(err_j["errors"]), 1)

        # Verify `emit_op_specs.py` + realistic `machine.toml` + `hw_profile.json` -> `kaze_kit.roofline`.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            machine_toml = tmp / "machine.toml"
            machine_toml.write_text(
                '[gpu]\nsm = "sm_89"\nintegrated = false\nvram_mib = 24576\n'
                '[host]\nisa = "avx2"\navailable_ram_mib = 65536\n'
                '[bandwidth]\nvram_gbps = 920.0\ndram_gpu_local_gbps = 75.0\ndram_all_numa_gbps = 75.0\n'
                'pcie_h2d_solo_gbps = 25.0\npcie_h2d_overlap_gbps = 20.0\ncpu_moe_overlap_gbps = 55.0\n'
                'nvme_odirect_read_gbps = 6.5\nnvme_odirect_write_gbps = 4.5\n',
                encoding="utf-8",
            )
            hw_json = tmp / "hw_profile.json"
            hw_json.write_text(
                json.dumps({
                    "device": {"sm_arch": "sm_89", "integrated": False, "l2_bytes": 72 * 1024 * 1024},
                    "vram_bw_by_rw_gbps": {"1.000": 920.0, "0.500": 840.0},
                    "working_set_sweep": [{"mib": 1, "read_warm_gbps": 4200.0}],
                    "microarch": {"graph_node_overhead_us": 2.4},
                    "gemm_sol_tflops": {"bf16": {"gemm": [{"m": 1024, "tflops": 280.0}]}},
                }),
                encoding="utf-8",
            )
            op_specs_out = tmp / "op_specs.json"
            r = subprocess.run(
                [sys.executable, str(EDGE_TPL / "scripts" / "emit_op_specs.py"), "--machine", str(machine_toml), "--hw-profile", str(hw_json), "--out", str(op_specs_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            ceilings = load_hardware_ceilings(machine_path=machine_toml, hw_profile_path=hw_json)
            self.assertEqual(ceilings["gpu"]["sm"], "sm_89")
            self.assertEqual(ceilings["gpu"]["l2_bytes"], 72 * 1024 * 1024)
            self.assertEqual(ceilings["gpu"]["vram_bw_by_rw_gbps"], {"1.000": 920.0, "0.500": 840.0})
            specs = json.loads(op_specs_out.read_text(encoding="utf-8"))["ops"]
            specs.append({
                "name": "tc_proj_bf16",
                "modality": "small_m_tc",
                "dtype": "bf16",
                "gemm_m": 1024,
                "flops": 280e9,
                "launch_overhead_ms": 0.0,
            })
            rep = analyze_roofline(
                ceilings,
                specs,
                {"example_gpu_scale": 0.01, "example_cpu_scale": 0.05, "tc_proj_bf16": 1.1},
            )
            self.assertEqual(rep["missing_specs"], [])
            self.assertEqual(rep["uncalibrated_ops"], [])
            self.assertEqual(len(rep["ops"]), 3)
            by_name = {o["name"]: o for o in rep["ops"]}
            self.assertEqual(by_name["tc_proj_bf16"]["engine"], "gpu_compute")
            self.assertAlmostEqual(by_name["tc_proj_bf16"]["floor_ms"], 1.0, places=3)
            self.assertEqual(by_name["tc_proj_bf16"]["verdict"], "CLOSED")

        # Verify neutral guard ABBA and canonical invariants payloads pass validators.
        self.assertTrue(
            validate_bench_compare_anti_goodhart(
                {
                    "mode": "abba_compare",
                    "screen_rejected": False,
                    "consistent_pairs": False,
                    "delta_pct": -0.05,
                    "ref": {"weighted": 100.0, "effective_context": 4096, "effective_seqs": 1, "dropped": 0},
                    "cand": {"weighted": 99.95, "effective_context": 4096, "effective_seqs": 1, "dropped": 0},
                },
                is_guard=True,
            )[0]
        )
        self.assertTrue(
            validate_invariants_verdict({
                "pass": True,
                "invariants": [
                    {"id": "I1_chunk_invariance", "status": "pass"},
                    {"id": "I3_graph_equivalence", "status": "not_applicable"},
                ],
            })[0]
        )


    def test_5_speculative_contract_before_gpu_loading(self) -> None:
        sys.path.insert(0, str(EDGE_TPL / "scripts"))
        try:
            from gen.workloads import validate_acceptance
        finally:
            sys.path.remove(str(EDGE_TPL / "scripts"))
        adapter = get_adapter(EDGE_TPL)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref = root / "ref.toml"
            cand = root / "cand.toml"
            header = '[[scenarios]]\nname="spec"\nphase="spec_decode"\nrows=4\ncontext=8\n'
            forced = header + 'acceptance="forced"\nmean_accept_length=2.5\n'
            natural = header + 'acceptance="natural"\nprompt="held out input"\n'
            raw = header + 'acceptance="raw_verify"\n'
            ref.write_text(forced)
            validate_acceptance(tomllib.loads(forced)["scenarios"][0])
            validate_edge_workload(ref)
            args = adapter.cmd_bench_compare(
                root / "a.json", root / "b.json", root, root, ref, [], screen_first=False,
                extra_args=["--compare-workload", str(cand)],
            )
            # Distinct valid controls must be rejected before either manifest is opened.
            for other, reason in [
                (forced + "acceptance_seed=1\n", "forced replay schedule mismatch"),
                (natural, "acceptance mode mismatch"), (raw, "acceptance mode mismatch"),
            ]:
                cand.write_text(other)
                validate_acceptance(tomllib.loads(other)["scenarios"][0])
                if other == raw:
                    with self.assertRaisesRegex(ValueError, "raw_verify"):
                        validate_edge_workload(cand)
                else:
                    validate_edge_workload(cand)
                result = self._run_edge(args[1:], cwd=root)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(reason, json.loads(result.stdout)["error"])
            for options in (dict(mean_accept_length=2.5), dict(accept_length_probs=[0, 0.5, 0.5, 0])):
                command = adapter.cmd_workload_from_trace(
                    root / "absent.json", root, ref, spec_acceptance="raw_verify", acceptance_seed=0, **options,
                )
                result = self._run_edge(command[1:], cwd=root)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("only forced acceptance", json.loads(result.stdout)["error"])
                self.assertEqual(ref.read_text(), forced)


if __name__ == "__main__":
    unittest.main()
