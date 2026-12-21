"""1-second pre-flight `kaze-kit doctor`: contract parity, UMA 2MiB health, locks, .venv."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any

from . import CONTROL_PLANE_MIN_VERSION, HW_PROFILE_FILE, KAZE_DIR, MACHINE_FILE
from .adapters import detect_runtime, get_adapter
from .lock import ensure_lockfiles, parse_buddyinfo_2mib_mib, parse_gpu_ids, query_gpu_processes, resolve_main_repo


def _check_git_clean(repo: Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
    except Exception as exc:
        return {"ok": False, "is_repo": False, "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "is_repo": False, "error": proc.stderr.strip()}
    dirty = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return {"ok": len(dirty) == 0, "is_repo": True, "dirty_count": len(dirty), "dirty": dirty[:20]}


def _check_uma_fragmentation(min_contiguous_gib: float = 4.0) -> dict[str, Any]:
    buddy = Path("/proc/buddyinfo")
    if not buddy.is_file():
        return {"checked": False, "warning": None}
    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    parsed = parse_buddyinfo_2mib_mib(buddy.read_text(encoding="utf-8", errors="replace"), page_size)
    gib = parsed["contiguous_2mib_mib"] / 1024.0
    warning = None
    if gib < min_contiguous_gib:
        warning = (
            f"Low contiguous >=2 MiB physical memory ({gib:.2f} GiB < {min_contiguous_gib:.1f} GiB); "
            "large KV pools on UMA hosts may degrade to 4 KiB pages (3x-15x TLB regression)."
        )
    return {"checked": True, "contiguous_2mib_gib": round(gib, 2), "warning": warning, "details": parsed}


def run_doctor(
    repo: Path,
    gpu: str = "0",
    runtime_override: str | None = None,
    skip_gpu: bool = False,
) -> dict[str, Any]:
    repo = repo.resolve()
    main_repo = resolve_main_repo(repo)
    det = detect_runtime(repo, runtime_override=runtime_override)
    adapter = get_adapter(repo, runtime_override=det.runtime)
    gpu_ids = parse_gpu_ids(gpu)

    warnings: list[str] = []
    errors: list[str] = []

    # 1. Runtime binary + 6-Verb Control Plane contract check
    contract_info: dict[str, Any] = {"available": adapter.binary_exists(), "binary": det.binary}
    if adapter.binary_exists():
        res = adapter.run_json(adapter.cmd_contract(), timeout=10)
        if res.returncode == 0 and res.parsed:
            cp_ver = int(res.parsed.get("control_plane_version", 0))
            contract_info["contract"] = res.parsed
            contract_info["compatible"] = cp_ver >= CONTROL_PLANE_MIN_VERSION
            if not contract_info["compatible"]:
                errors.append(
                    f"Runtime `{det.binary}` control_plane_version={cp_ver} < required {CONTROL_PLANE_MIN_VERSION}"
                )
        else:
            contract_info["compatible"] = False
            errors.append(
                f"Runtime `{det.binary}` failed `contract --json` (rc={res.returncode}); requires control_plane_version >= {CONTROL_PLANE_MIN_VERSION}."
            )
    else:
        warnings.append(f"Runtime binary `{det.binary}` not found in PATH or {adapter.env_binary_var}.")

    # 2. Pre-create canonical lock inodes on primary repo
    locks = ensure_lockfiles(main_repo, gpu_ids, host_bench=True)

    # 3. Git (current worktree) & shared workspace state (primary repo fallback for worktrees/lanes)
    git_info = _check_git_clean(repo)
    venv_rel = Path(".venv") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    venv_py = (repo / venv_rel) if (repo / venv_rel).is_file() else (main_repo / venv_rel)
    kaze_dir = main_repo / KAZE_DIR
    machine_toml = kaze_dir / MACHINE_FILE
    hw_profile_json = kaze_dir / HW_PROFILE_FILE
    if not venv_py.is_file():
        warnings.append(f"Missing `{venv_rel.as_posix()}`; run `uv sync --python 3.12` once.")

    # 4. Zero-Vendor hygiene check
    forbidden_dirs = [d for d in ("prebuilt", "third_party", "upstreams.json") if (repo / d).exists()]
    if forbidden_dirs:
        warnings.append(f"Forbidden vendor paths present ({', '.join(forbidden_dirs)}); Kaze model packages follow Zero-Vendor.")

    # 5. GPU & UMA fragmentation check
    gpu_info: dict[str, Any] = {"skipped": skip_gpu}
    if not skip_gpu:
        gpu_info = query_gpu_processes(gpu_ids)
        if gpu_info.get("ok") and gpu_info.get("processes"):
            warnings.append(f"Active external GPU processes detected: {len(gpu_info['processes'])}")

    uma_info = _check_uma_fragmentation()
    if uma_info.get("warning"):
        warnings.append(str(uma_info["warning"]))

    return {
        "ok": len(errors) == 0,
        "main_repo": str(main_repo),
        "detection": det.to_dict(),
        "contract": contract_info,
        "git": git_info,
        "venv_python": str(venv_py) if venv_py.is_file() else None,
        "machine_toml": str(machine_toml) if machine_toml.is_file() else None,
        "hw_profile_json": str(hw_profile_json) if hw_profile_json.is_file() else None,
        "anchor_exists": (kaze_dir / "anchor").is_dir(),
        "locks": [str(p) for p in locks],
        "gpu": gpu_info,
        "uma_2mib": uma_info,
        "errors": errors,
        "warnings": warnings,
    }
