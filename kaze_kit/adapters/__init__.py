"""Runtime adapters targeting Kaze's unified 6-Verb JSON Agent Control Plane."""

from __future__ import annotations

from pathlib import Path
import tomllib

from .base import RuntimeAdapter, RuntimeDetection
from .kaze_core import KazeCoreAdapter
from .kaze_edge import KazeEdgeAdapter

ADAPTERS: dict[str, type[RuntimeAdapter]] = {
    "kaze-core": KazeCoreAdapter,
    "kaze-edge": KazeEdgeAdapter,
}


def detect_runtime(repo: Path, runtime_override: str | None = None) -> RuntimeDetection:
    """Detect model package runtime from `model.toml` (or explicit override)."""
    repo = repo.resolve()
    model_toml = repo / "model.toml"
    declared: str | None = None
    model_meta: dict = {}

    if model_toml.is_file():
        data = tomllib.loads(model_toml.read_text(encoding="utf-8"))
        model_meta = data
        declared = data.get("model", {}).get("runtime") if isinstance(data.get("model"), dict) else None
        if not declared:
            rt_val = data.get("runtime")
            declared = rt_val if isinstance(rt_val, str) else (rt_val.get("name") if isinstance(rt_val, dict) else None)

    runtime = runtime_override or declared
    if not runtime:
        if (repo / "kaze-edge.toml").is_file() or (repo / "kaze-edge.toml.example").is_file():
            runtime = "kaze-edge"
        elif (repo / "kaze-core.toml").is_file() or (repo / "kaze-core.toml.example").is_file():
            runtime = "kaze-core"
        elif (repo / "scripts" / "pack.py").is_file() or (repo / "kernels" / "cpu").is_dir():
            runtime = "kaze-edge"
        else:
            runtime = "kaze-core"

    if runtime not in ADAPTERS:
        raise ValueError(
            f"Unsupported runtime '{runtime}'. Expected one of: {', '.join(sorted(ADAPTERS))}"
        )

    adapter = ADAPTERS[runtime](repo)
    return RuntimeDetection(
        repo=repo,
        runtime=runtime,
        binary=adapter.resolve_binary(),
        schema_version=adapter.schema_version,
        config_file=adapter.config_filename,
        required_refs=adapter.required_refs(),
        model_meta=model_meta,
    )


def get_adapter(repo: Path, runtime_override: str | None = None) -> RuntimeAdapter:
    det = detect_runtime(repo, runtime_override=runtime_override)
    return ADAPTERS[det.runtime](det.repo)


__all__ = [
    "ADAPTERS",
    "KazeCoreAdapter",
    "KazeEdgeAdapter",
    "RuntimeAdapter",
    "RuntimeDetection",
    "detect_runtime",
    "get_adapter",
]
