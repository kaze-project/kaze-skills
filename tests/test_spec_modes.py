"""Exercise the edge input contract and both sides of an ABBA result without a GPU."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from kaze_kit.adapters import get_adapter
from kaze_kit.campaign import init_campaign
from kaze_kit.cli import build_parser
from kaze_kit.gate import run_g3_g4_abba, validate_bench_compare_anti_goodhart
from kaze_kit.speculation import check_edge_report, validate_edge_workload


HEADER = '[[scenarios]]\nname="spec"\nphase="spec_decode"\nrows=4\nseqs=2\ncontext=8\n'
FORCED = HEADER + 'acceptance="forced"\naccept_length_probs=[0.5,0,0,0.5]\nacceptance_seed=13\n'
NATURAL = HEADER + 'acceptance="natural"\nprompt="held out input"\n'
GUARD = '[[scenarios]]\nname="batch"\nphase="decode"\nseqs=4\ncontext=64\n'


def report(mode: str) -> dict:
    row = {
        "name": "spec", "phase": "spec_decode", "weight": 1, "context": 8, "seqs": 2,
        "rows": 4, "acceptance": mode, "delta_pct": 1.0,
    }
    if mode == "forced":
        row.update(acceptance_seed=13, timing_scope="draft_verify", accept_length_probs=[0.5, 0, 0, 0.5])
    for side in ("ref", "cand"):
        row[f"{side}_acceptance"] = mode
        row[f"{side}_verify_tok_s"] = 80
        row[f"{side}_tok_s"] = 50
        row[f"{side}_simulated_tok_s" if mode == "forced" else f"{side}_effective_tok_s"] = 50
        row[f"{side}_mean_forced_tokens" if mode == "forced" else f"{side}_mean_accepted_tokens"] = 2.5
    return {"scenarios": [row]}


class TestSpecModes(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.repo = Path(root.name)
        self.model = self.repo / "model.toml"
        self.model.write_text('[model]\nruntime="kaze-edge"\n', encoding="utf-8")
        (self.repo / "workloads").mkdir()
        self.serve = self.repo / "workloads" / "serve.toml"
        self.guard = self.repo / "workloads" / "guard.toml"
        self.guard.write_text(GUARD, encoding="utf-8")

    def test_compiler_flags_and_objectives(self):
        args = (self.repo / "m.json", self.repo / "traces", self.serve)
        adapter = get_adapter(self.repo)
        self.assertNotIn("--spec-tokens", adapter.cmd_workload_from_trace(*args))
        cmd = adapter.cmd_workload_from_trace(
            *args, spec_acceptance="forced", accept_length_probs=[0.25, 0.75], acceptance_seed=0,
        )
        for flag, value in (("--spec-acceptance", "forced"), ("--accept-length-probs", "0.25,0.75"),
                            ("--acceptance-seed", "0")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        cmd = adapter.cmd_workload_from_trace(*args, mean_accept_length=2.5)
        self.assertEqual(cmd[cmd.index("--mean-accept-length") + 1], "2.5")
        self.model.write_text('[model]\nruntime="kaze-core"\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            get_adapter(self.repo).cmd_workload_from_trace(*args, spec_acceptance="raw_verify")
        parser = build_parser()
        for command in (
            ["campaign", "init"],
            ["gate", "g4", "--ref-manifest", "a", "--cand-manifest", "b", "--ref-kernels", "a",
             "--cand-kernels", "b", "--weights", "w"],
        ):
            self.assertEqual(parser.parse_args(command).spec_objective, "system")
            self.assertEqual(parser.parse_args(command + ["--spec-objective", "algorithm"]).spec_objective, "algorithm")

    def test_raw_and_invalid_controls_never_acquire_a_lease(self):
        adapter = get_adapter(self.repo)
        with patch("kaze_kit.gate.acquire_lease") as lease:
            for text in [
                HEADER + 'acceptance="raw_verify"\n', HEADER + 'acceptance="forced"\n',
                FORCED + 'prompt="x"\n', FORCED + "mean_accept_length=2\n",
                FORCED.replace("[0.5,0,0,0.5]", "[0.2,0,0,0.5]"),
                FORCED.replace("[0.5,0,0,0.5]", "[0.2,0.8]"),
                FORCED.replace("13", "-1"), NATURAL + "mean_accept_length=3\n",
                HEADER + 'acceptance="forced"\nmean_accept_length=nan\n',
                HEADER + 'acceptance="forced"\nmean_accept_length=true\n',
            ]:
                self.serve.write_text(text, encoding="utf-8")
                v = run_g3_g4_abba(self.repo, adapter, self.model, self.model, self.repo, self.repo,
                                    self.serve, self.guard, [])
                self.assertFalse(v.passed, text)
                self.assertIn("invalid_workload", v.reason)
            lease.assert_not_called()

    def test_campaign_pins_natural_algorithm_objective(self):
        for text in (GUARD, FORCED, NATURAL + "weight=0\n"):
            self.serve.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                init_campaign(self.repo, spec_objective="algorithm")
        self.serve.write_text(NATURAL, encoding="utf-8")
        (self.repo / ".gitignore").write_text(".kaze/\n", encoding="utf-8")
        for args in (["init", "-q", "-b", "main"], ["add", "."],
                     ["-c", "user.name=Test", "-c", "user.email=test@kaze.local", "commit", "-qm", "fixture"]):
            subprocess.run(["git", *args], cwd=self.repo, check=True)
        with patch("kaze_kit.campaign.parse_gpu_ids", return_value=[0]), \
                patch("kaze_kit.campaign.ensure_lockfiles"), \
                patch("kaze_kit.campaign._resolve_target_key", return_value="test"):
            run = init_campaign(self.repo, spec_objective="algorithm")
        cfg = json.loads((Path(run["run_dir"]) / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["spec_objective"], "algorithm")
        self.guard.write_text(FORCED, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "natural"):
            validate_edge_workload(self.guard, spec_objective="algorithm", guard=True)

    def test_measured_and_simulated_metrics_cannot_be_substituted(self):
        for mode, text in (("forced", FORCED), ("natural", NATURAL)):
            self.serve.write_text(text, encoding="utf-8")
            expected = validate_edge_workload(self.serve)
            self.assertIsNone(check_edge_report(report(mode), expected))
            self.assertIsNotNone(check_edge_report({"scenarios": []}, expected))
            self.assertIsNotNone(check_edge_report(report("forced" if mode == "natural" else "natural"), expected))
            for bad in [{"cand_acceptance": "raw_verify"}, {"rows": 2}, {"seqs": 1},
                        {"synthetic_verify": True}, {"ref_verify_tok_s": float("nan")}, {"cand_verify_tok_s": 100}]:
                payload = report(mode)
                payload["scenarios"][0].update(bad)
                self.assertIsNotNone(check_edge_report(payload, expected), bad)
            if mode == "forced":
                for bad in [{"acceptance_seed": 14}, {"cand_mean_forced_tokens": 2.0}, {"ref_simulated_tok_s": 0},
                            {"mean_accept_length": 2.5}, {"accept_length_probs": [0, 0.5, 0.5, 0]},
                            {"ref_effective_tok_s": 50}, {"accept_length_probs": [0.5, False, 0, 0.5]}]:
                    payload = report(mode)
                    payload["scenarios"][0].update(bad)
                    self.assertIsNotNone(check_edge_report(payload, expected))

    def test_summary_checks_pinned_calibration_and_rounded_rates(self):
        self.serve.write_text(FORCED.replace("accept_length_probs=[0.5,0,0,0.5]", "mean_accept_length=2.5"))
        expected = validate_edge_workload(self.serve)
        payload = report("forced")
        row = payload["scenarios"][0]
        del row["accept_length_probs"]
        self.assertIsNotNone(check_edge_report(payload, expected))
        row["mean_accept_length"] = 3.0
        self.assertIsNotNone(check_edge_report(payload, expected))
        row["mean_accept_length"] = 2.5
        self.assertIsNone(check_edge_report(payload, expected))
        # A short run need not realize the exact requested mean.
        for side in ("ref", "cand"):
            row[f"{side}_mean_forced_tokens"] = 2.333
            row[f"{side}_verify_tok_s"] = 400000
            row[f"{side}_tok_s"] = row[f"{side}_simulated_tok_s"] = 233333.33
        self.assertIsNone(check_edge_report(payload, expected))
        self.serve.write_text(NATURAL)
        payload = report("natural")
        payload["scenarios"][0]["cand_simulated_tok_s"] = 50
        self.assertIsNotNone(check_edge_report(payload, validate_edge_workload(self.serve)))

    def test_batched_guard_cannot_hide_behind_positive_aggregate(self):
        self.guard.write_text(GUARD + GUARD.replace("batch", "other").replace("seqs=4", "seqs=1"), encoding="utf-8")
        expected = validate_edge_workload(self.guard, guard=True)
        side = {"effective_context": 64, "effective_seqs": 4, "dropped": 0}
        rows = [dict(name=n, phase="decode", context=64, seqs=b, rows=1, weight=1, delta_pct=d)
                for n, b, d in [("batch", 4, -3), ("other", 1, 15)]]
        payload = dict(ref=side, cand=side, scenarios=rows, delta_pct=5, consistent_pairs=True)
        rows[0]["ref_spread_pct"] = 0.3
        rows[0]["cand_spread_pct"] = 0.6
        ok, reason, metrics = validate_bench_compare_anti_goodhart(payload, is_guard=True, expected_edge=expected)
        self.assertFalse(ok)
        self.assertIn("guard_scenario_regressed:batch", reason)
        regressed = metrics["guard_regressions"]
        self.assertEqual(list(regressed), ["batch"])
        self.assertEqual(regressed["batch"]["delta_pct"], -3)
        self.assertEqual(regressed["batch"]["cand_spread_pct"], 0.6)
        rows[0]["delta_pct"] = -1.5
        self.assertTrue(validate_bench_compare_anti_goodhart(payload, is_guard=True, expected_edge=expected)[0])
