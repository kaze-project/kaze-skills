"""Runtime adapter for `kaze-edge` (vertical VRAM/DRAM/NVMe + cpu_cabi, schema edge-1)."""

from __future__ import annotations

from pathlib import Path

from .. import KAZE_DIR, MACHINE_FILE
from ..lock import parse_gpu_ids, resolve_main_repo
from .base import RuntimeAdapter


class KazeEdgeAdapter(RuntimeAdapter):
    runtime_name = "kaze-edge"
    default_binary = "kaze-edge"
    env_binary_var = "KAZE_EDGE_BIN"
    schema_version = "edge-1"
    config_filename = "kaze-edge.toml"
    has_cpu_kernels = True
    has_nvme_pack = True

    def _gpu_arg(self, gpu: int | str) -> str:
        """`kaze-edge` binds multi-GPU placement in manifest arenas and takes primary GPU ordinal."""
        return str(parse_gpu_ids(gpu)[0])

    def _weight_args(self, weights: list[Path]) -> list[str]:
        """`kaze-edge` takes primary `--weights` plus optional `--draft-weights`."""
        if not weights:
            return []
        if len(weights) > 2:
            raise ValueError(
                f"`kaze-edge` accepts at most 2 weight directories (--weights and --draft-weights), got {len(weights)}."
            )
        args = ["--weights", str(weights[0])]
        if len(weights) > 1:
            args += ["--draft-weights", str(weights[1])]
        return args

    def _machine_args(self) -> list[str]:
        main_repo = resolve_main_repo(self.repo)
        machine = main_repo / KAZE_DIR / MACHINE_FILE
        return ["--machine", str(machine)] if machine.is_file() else []

    def required_refs(self) -> dict[str, list[str]]:
        return {
            "kaze-bringup": [
                "references/kaze_edge_schema_v1.md",
                "references/cpu_cabi.md",
                "references/verification_gates.md",
                "references/closing_docs.md",
            ],
            "kaze-roofline": [
                "references/roofline_math.md",
                "references/op_specs_schema.md",
                "references/practical_ceilings.md",
                "references/ncu_playbook.md",
                "references/arch_cheatsheet.md",
            ],
            "kaze-optimize": [
                "references/macro_lhf_checklist.md",
                "references/dispatch_and_concurrency.md",
                "references/ralph_epoch_guide.md",
            ],
            "kaze-explore": [
                "tracks/compression.md",
                "tracks/speculation.md",
                "tracks/sparsity.md",
                "tracks/topology.md",
                "tracks/integrate.md",
            ],
        }
