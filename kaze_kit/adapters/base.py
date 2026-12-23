"""Abstract 6-Verb JSON Agent Control Plane (`control_plane_version >= 1`) for Kaze runtimes."""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from ..lock import format_gpu_spec


@dataclasses.dataclass(frozen=True)
class RuntimeDetection:
    repo: Path
    runtime: str
    binary: str
    schema_version: str
    config_file: str
    required_refs: dict[str, list[str]]
    model_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": str(self.repo),
            "runtime": self.runtime,
            "binary": self.binary,
            "schema_version": self.schema_version,
            "config_file": self.config_file,
            "required_refs": self.required_refs,
        }


@dataclasses.dataclass
class CommandResult:
    cmd: list[str]
    returncode: int
    stdout: str
    stderr: str
    parsed: dict[str, Any] | None = None


class RuntimeAdapter(ABC):
    """Thin adapter binding `kaze-kit` strictly to the unified 6-Verb v1 Control Plane."""

    runtime_name: str = ""
    default_binary: str = ""
    env_binary_var: str = ""
    schema_version: str = ""
    config_filename: str = ""
    has_cpu_kernels: bool = False
    has_nvme_pack: bool = False

    def __init__(self, repo: Path) -> None:
        self.repo = repo.resolve()

    def resolve_binary(self) -> str:
        env_val = os.environ.get(self.env_binary_var, "").strip()
        if env_val:
            return env_val
        return shutil.which(self.default_binary) or self.default_binary

    def binary_exists(self) -> bool:
        b = self.resolve_binary()
        return Path(b).is_file() or shutil.which(b) is not None

    @abstractmethod
    def required_refs(self) -> dict[str, list[str]]:
        """Map skill name -> runtime-specific reference files to load conditionally."""

    def _weight_args(self, weights: list[Path]) -> list[str]:
        out: list[str] = []
        for w in weights:
            out += ["--weights", str(w)]
        return out

    def _machine_args(self) -> list[str]:
        return []

    def _gpu_arg(self, gpu: int | str) -> str:
        return format_gpu_spec(gpu)

    # --- Unified 6-Verb JSON Agent Control Plane (`control_plane_version >= 1`) ---

    def cmd_workload_from_trace(
        self,
        manifest: Path,
        trace_dir: Path,
        out_path: Path,
        *,
        spec_tokens: Path | None = None,
        spec_acceptance: str | None = None,
        mean_accept_length: float | None = None,
        accept_length_probs: list[float] | None = None,
        acceptance_seed: int | None = None,
        gpu: int | str | None = None,
    ) -> list[str]:
        cmd = [
            self.resolve_binary(),
            "workload",
            "--manifest",
            str(manifest),
            "--trace",
            str(trace_dir),
            "--out",
            str(out_path),
            "--json",
            *self._machine_args(),
        ]
        if any(v is not None for v in (spec_tokens, spec_acceptance, mean_accept_length, accept_length_probs, acceptance_seed)):
            if self.runtime_name != "kaze-edge":
                raise ValueError("speculative workload flags require kaze-edge")
            if spec_tokens is not None:
                cmd += ["--spec-tokens", str(spec_tokens)]
            if spec_acceptance is not None:
                cmd += ["--spec-acceptance", spec_acceptance]
            if mean_accept_length is not None:
                cmd += ["--mean-accept-length", str(mean_accept_length)]
            if accept_length_probs is not None:
                cmd += ["--accept-length-probs", ",".join(map(str, accept_length_probs))]
            if acceptance_seed is not None:
                cmd += ["--acceptance-seed", str(acceptance_seed)]
        if gpu is not None and self.runtime_name == "kaze-edge":
            cmd += ["--gpu", self._gpu_arg(gpu)]
        return cmd

    def cmd_contract(self) -> list[str]:
        return [self.resolve_binary(), "contract", "--json"]

    def cmd_calibrate(self, out_path: Path, gpu: int | str | None = None, nvme_dir: Path | None = None) -> list[str]:
        cmd = [self.resolve_binary(), "calibrate", "--out", str(out_path), "--json"]
        if gpu is not None:
            cmd += ["--gpu", self._gpu_arg(gpu)]
        if nvme_dir is not None and self.has_nvme_pack:
            cmd += ["--nvme-dir", str(nvme_dir)]
        return cmd

    def cmd_verify(
        self,
        manifest: Path,
        kernels_dir: Path | None = None,
        check_abi: bool = True,
        gpu: int | str | None = None,
    ) -> list[str]:
        cmd = [self.resolve_binary(), "verify", str(manifest), "--json", *self._machine_args()]
        if gpu is not None and self.runtime_name == "kaze-edge":
            cmd += ["--gpu", self._gpu_arg(gpu)]
        if kernels_dir is not None:
            cmd += ["--kernels", str(kernels_dir)]
            if check_abi:
                cmd.append("--check-abi")
        return cmd

    def cmd_test_invariants(
        self,
        manifest: Path,
        kernels_dir: Path,
        weights: list[Path],
        gpu: int | str = 0,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        cmd = [
            self.resolve_binary(),
            "test",
            "invariants",
            "--manifest",
            str(manifest),
            "--kernels",
            str(kernels_dir),
            "--gpu",
            self._gpu_arg(gpu),
            "--json",
            *self._machine_args(),
            *self._weight_args(weights),
        ]
        if extra_args:
            cmd += extra_args
        return cmd

    def cmd_test_span(
        self,
        ref_manifest: Path,
        cand_manifest: Path,
        ref_kernels: Path,
        cand_kernels: Path,
        weights: list[Path],
        gpu: int | str = 0,
    ) -> list[str]:
        return [
            self.resolve_binary(),
            "test",
            "span",
            "--ref",
            str(ref_manifest),
            "--cand",
            str(cand_manifest),
            "--kernels",
            str(ref_kernels),
            "--cand-kernels",
            str(cand_kernels),
            "--gpu",
            self._gpu_arg(gpu),
            "--json",
            *self._machine_args(),
            *self._weight_args(weights),
        ]

    def cmd_test_logits_record(
        self,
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
    ) -> list[str]:
        cmd = [
            self.resolve_binary(),
            "test",
            "logits",
            "record",
            "--manifest",
            str(manifest),
            "--kernels",
            str(kernels_dir),
            "--gpu",
            self._gpu_arg(gpu),
            "--out",
            str(out_dir),
            "--json",
            *self._machine_args(),
            *self._weight_args(weights),
        ]
        if questions is not None:
            cmd += ["--questions", str(questions)]
        if capacity is not None:
            cmd += ["--capacity", str(capacity)]
        if logits_buffer:
            cmd += ["--logits-buffer", logits_buffer]
        if steps is not None:
            cmd += ["--steps", str(steps)]
        if prompt is not None:
            cmd += ["--prompt", prompt]
        if tokens is not None:
            cmd += ["--tokens", tokens]
        if decode_tokens is not None:
            cmd += ["--decode-tokens", decode_tokens]
        if tokenizer is not None:
            cmd += ["--tokenizer", str(tokenizer)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        return cmd

    def cmd_test_logits_check(
        self,
        manifest: Path,
        kernels_dir: Path,
        weights: list[Path],
        anchor_dir: Path,
        gpu: int | str = 0,
        max_prompts: int | None = None,
        kl_limit: float | None = None,
        median_kl_limit: float | None = None,
        max_regret_1: int | None = None,
        rows: int | None = None,
        capacity: int | None = None,
        logits_buffer: str | None = None,
    ) -> list[str]:
        cmd = [
            self.resolve_binary(),
            "test",
            "logits",
            "check",
            "--manifest",
            str(manifest),
            "--kernels",
            str(kernels_dir),
            "--ref",
            str(anchor_dir),
            "--gpu",
            self._gpu_arg(gpu),
            "--json",
            *self._machine_args(),
            *self._weight_args(weights),
        ]
        if max_prompts is not None:
            cmd += ["--max-prompts", str(max_prompts)]
        if kl_limit is not None:
            cmd += ["--kl", str(kl_limit)]
        if median_kl_limit is not None:
            cmd += ["--median-kl", str(median_kl_limit)]
        if max_regret_1 is not None:
            cmd += ["--max-regret-1", str(max_regret_1)]
        if rows is not None:
            cmd += ["--rows", str(rows)]
        if capacity is not None:
            cmd += ["--capacity", str(capacity)]
        if logits_buffer:
            cmd += ["--logits-buffer", logits_buffer]
        return cmd

    def cmd_bench_compare(
        self,
        ref_manifest: Path,
        cand_manifest: Path,
        ref_kernels: Path,
        cand_kernels: Path,
        workload: Path,
        weights: list[Path],
        gpu: int | str = 0,
        abba_rounds: int = 2,
        screen_first: bool = True,
        screen_min_delta_pct: float = -0.2,
        fail_on_dropped: bool = True,
        watchdog_secs: int | None = None,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        cmd = [
            self.resolve_binary(),
            "bench",
            "--manifest",
            str(ref_manifest),
            "--kernels",
            str(ref_kernels),
            "--compare",
            str(cand_manifest),
            "--compare-kernels",
            str(cand_kernels),
            "--workload",
            str(workload),
            "--gpu",
            self._gpu_arg(gpu),
            "--abba-rounds",
            str(abba_rounds),
            "--json",
            *self._machine_args(),
            *self._weight_args(weights),
        ]
        if screen_first:
            cmd += ["--screen-first", "--screen-min-delta-pct", str(screen_min_delta_pct)]
        if fail_on_dropped:
            cmd.append("--fail-on-dropped")
        if watchdog_secs is not None:
            cmd += ["--watchdog-secs", str(watchdog_secs)]
        if extra_args:
            cmd += extra_args
        return cmd

    @staticmethod
    def parse_json_output(stdout: str) -> dict[str, Any] | None:
        """Fail-closed JSON extractor that tolerates leading logs but rejects multi-JSON injection."""
        text = stdout.strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        found_dicts: list[dict[str, Any]] = []
        pos = 0
        n = len(text)
        while pos < n:
            brace = text.find("{", pos)
            if brace == -1:
                break
            if brace > 0 and text[brace - 1] not in "\n\r\t ":
                pos = brace + 1
                continue
            try:
                obj, end = decoder.raw_decode(text, brace)
            except json.JSONDecodeError:
                pos = brace + 1
                continue
            if isinstance(obj, dict):
                found_dicts.append(obj)
                if len(found_dicts) > 1:
                    return None
                pos = end
            else:
                pos = end

        return found_dicts[0] if len(found_dicts) == 1 else None

    def run_json(self, cmd: list[str], cwd: Path | None = None, timeout: int | None = None) -> CommandResult:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or self.repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
        return CommandResult(
            cmd=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            parsed=self.parse_json_output(proc.stdout),
        )
