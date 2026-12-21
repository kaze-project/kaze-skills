"""Runtime adapter for `kaze-core` (datacenter / UMA / multi-GPU, schema v7)."""

from __future__ import annotations

from .base import RuntimeAdapter


class KazeCoreAdapter(RuntimeAdapter):
    runtime_name = "kaze-core"
    default_binary = "kaze-core"
    env_binary_var = "KAZE_CORE_BIN"
    schema_version = "7"
    config_filename = "kaze-core.toml"
    has_cpu_kernels = False
    has_nvme_pack = False

    def required_refs(self) -> dict[str, list[str]]:
        return {
            "kaze-bringup": [
                "references/kaze_core_schema_v7.md",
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
