"""1-second pre-flight `kaze-kit doctor`: contract parity, UMA 2MiB health, host platform, locks, .venv."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

from . import CONTROL_PLANE_MIN_VERSION, HW_PROFILE_FILE, KAZE_DIR, MACHINE_FILE
from .adapters import detect_runtime, get_adapter
from .lock import ensure_lockfiles, parse_buddyinfo_2mib_mib, parse_gpu_ids, query_gpu_processes, resolve_main_repo, visible_gpu_selectors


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


def _read_meminfo_gib() -> dict[str, float]:
    mi = Path("/proc/meminfo")
    if not mi.is_file():
        return {}
    out: dict[str, float] = {}
    for line in mi.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "Cached:")):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                out[parts[0].rstrip(":").lower()] = round(int(parts[1]) / (1024.0 * 1024.0), 2)
    return out


def _detect_is_uma(
    machine_toml: Path, hw_profile_json: Path, skip_gpu: bool, gpu_id: int | None = None
) -> bool | None:
    if machine_toml.is_file():
        try:
            m = tomllib.loads(machine_toml.read_text(encoding="utf-8"))
            primary = m.get("gpu", {})
            inventory = {primary.get("index", 0): primary}
            inventory.update({g["index"]: g for g in m.get("gpus", [])})
            selected = primary if gpu_id is None else inventory.get(gpu_id, {})
            if isinstance(selected.get("integrated"), bool):
                return selected["integrated"]
        except Exception:
            pass
    if hw_profile_json.is_file():
        try:
            hw = json.loads(hw_profile_json.read_text(encoding="utf-8"))
            if isinstance(hw.get("device", {}).get("integrated"), bool):
                return bool(hw["device"]["integrated"])
        except Exception:
            pass
    if not skip_gpu:
        try:
            cmd = ["nvidia-smi"]
            if gpu_id is not None:
                cmd += ["-i", visible_gpu_selectors([gpu_id])[0]]
            cmd += ["--query-gpu=memory.total", "--format=csv,noheader,nounits"]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=5,
            )
            if proc.returncode == 0:
                first = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
                if first in ("[N/A]", "[Not Supported]") or first.upper() in ("N/A", "NOT SUPPORTED"):
                    return True
                try:
                    if float(first) > 0.0:
                        return False
                except ValueError:
                    pass
        except Exception:
            pass
    return None


def _probe_cpu_isa() -> tuple[str, list[str]]:
    mach = platform.machine().lower()
    ci = Path("/proc/cpuinfo")
    if not ci.is_file():
        return "scalar", []
    sets: list[set[str]] = []
    for line in ci.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl = k.strip().lower()
        if (mach in ("x86_64", "amd64") and kl == "flags") or (
            mach in ("aarch64", "arm64") and kl == "features"
        ):
            toks = set(v.strip().lower().split())
            if toks:
                sets.append(toks)
    if not sets:
        return "scalar", []
    common = set.intersection(*sets)
    if mach in ("x86_64", "amd64"):
        avx512_base = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "fma", "f16c"}
        avx2_base = {"avx2", "fma", "f16c"}
        detected = [
            f
            for f in (
                "avx2",
                "fma",
                "f16c",
                "avx_vnni",
                "avx512f",
                "avx512bw",
                "avx512vl",
                "avx512dq",
                "avx512_vnni",
                "avx512_bf16",
                "amx_tile",
                "amx_bf16",
                "amx_int8",
            )
            if f in common
        ]
        if (avx512_base | {"avx512_vnni", "avx512_bf16", "amx_tile", "amx_bf16", "amx_int8"}) <= common:
            tier = "amx"
        elif (avx512_base | {"avx512_vnni", "avx512_bf16"}) <= common:
            tier = "avx512_bf16"
        elif (avx512_base | {"avx512_vnni"}) <= common:
            tier = "avx512_vnni"
        elif avx512_base <= common:
            tier = "avx512"
        elif (avx2_base | {"avx_vnni"}) <= common:
            tier = "avx_vnni"
        elif avx2_base <= common:
            tier = "avx2"
        else:
            tier = "scalar"
        return tier, detected
    if mach in ("aarch64", "arm64"):
        detected = [f for f in ("asimd", "neon", "asimddp", "bf16", "i8mm", "sve", "sve2") if f in common]
        if {"sve2", "bf16", "i8mm"} <= common:
            tier = "sve2"
        elif "sve" in common:
            tier = "sve"
        elif {"i8mm", "bf16"} <= common:
            tier = "i8mm"
        elif "bf16" in common:
            tier = "bf16"
        elif "asimddp" in common:
            tier = "dotprod"
        elif "asimd" in common or "neon" in common:
            tier = "neon"
        else:
            tier = "scalar"
        return tier, detected
    return "scalar", []


def _check_host_platform() -> dict[str, Any]:
    arch = platform.machine()
    cpu_isa, cpu_features = _probe_cpu_isa()
    memlock: dict[str, Any] = {"checked": False}
    if resource is not None and hasattr(resource, "RLIMIT_MEMLOCK"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            inf = getattr(resource, "RLIM_INFINITY", -1)
            memlock = {
                "checked": True,
                "soft_bytes": soft,
                "hard_bytes": hard,
                "unlimited": soft == inf,
            }
        except OSError:
            pass
    numa_online = None
    numa_nodes = 1
    online_path = Path("/sys/devices/system/node/online")
    if online_path.is_file():
        numa_online = online_path.read_text(encoding="utf-8", errors="replace").strip()
        cnt = 0
        for part in numa_online.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                if a.isdigit() and b.isdigit():
                    cnt += max(0, int(b) - int(a) + 1)
            elif part.isdigit():
                cnt += 1
        if cnt > 0:
            numa_nodes = cnt
    return {
        "arch": arch,
        "cpu_isa": cpu_isa,
        "cpu_features": cpu_features,
        "memlock": memlock,
        "numa_online": numa_online,
        "numa_nodes": numa_nodes,
        "meminfo_gib": _read_meminfo_gib(),
    }


def _check_uma_fragmentation(min_contiguous_gib: float = 4.0, is_uma: bool | None = None) -> dict[str, Any]:
    buddy = Path("/proc/buddyinfo")
    if not buddy.is_file():
        return {"checked": False, "warning": None}
    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    parsed = parse_buddyinfo_2mib_mib(buddy.read_text(encoding="utf-8", errors="replace"), page_size)
    gib = parsed["contiguous_2mib_mib"] / 1024.0
    meminfo = _read_meminfo_gib()
    warning = None
    if gib < min_contiguous_gib and is_uma is not False:
        base_kib = max(1, page_size // 1024)
        cache_hint = ""
        if meminfo.get("cached", 0.0) >= 2.0:
            cache_hint = f" (clean page cache={meminfo['cached']:.1f} GiB, MemAvailable={meminfo.get('memavailable', 0.0):.1f} GiB)"
        warning = (
            f"Low contiguous >=2 MiB physical memory ({gib:.2f} GiB < {min_contiguous_gib:.1f} GiB){cache_hint}; "
            f"large KV pools on UMA hosts may degrade to {base_kib} KiB base pages (3x-15x TLB regression)."
        )
    return {
        "checked": True,
        "is_uma": is_uma,
        "contiguous_2mib_gib": round(gib, 2),
        "meminfo_gib": meminfo,
        "warning": warning,
        "details": parsed,
    }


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

    # 1. Runtime binary + 6-Verb Control Plane contract check (strict typing & parity)
    contract_info: dict[str, Any] = {"available": adapter.binary_exists(), "binary": det.binary}
    if adapter.binary_exists():
        res = adapter.run_json(adapter.cmd_contract(), timeout=10)
        if res.returncode == 0 and isinstance(res.parsed, dict):
            parsed = res.parsed
            raw_ver = parsed.get("control_plane_version")
            cp_ver = raw_ver if (isinstance(raw_ver, int) and not isinstance(raw_ver, bool)) else None
            contract_info["contract"] = parsed
            c_errors: list[str] = []
            if cp_ver is None or cp_ver < CONTROL_PLANE_MIN_VERSION:
                c_errors.append(
                    f"Runtime `{det.binary}` control_plane_version={raw_ver!r} < required {CONTROL_PLANE_MIN_VERSION}"
                )
            rt_name = parsed.get("runtime")
            if rt_name is not None and rt_name != det.runtime:
                c_errors.append(f"Runtime contract mismatch: expected runtime `{det.runtime}`, got `{rt_name}`")
            sv = parsed.get("schema_version")
            if sv is not None and str(sv) != str(det.schema_version):
                c_errors.append(
                    f"Runtime contract schema_version mismatch: expected `{det.schema_version}`, got `{sv}`"
                )
            if det.runtime == "kaze-edge":
                abi_v = parsed.get("cpu_abi_version")
                ctx_b = parsed.get("cpu_ctx_bytes")
                if abi_v is not None and (isinstance(abi_v, bool) or abi_v != 1):
                    c_errors.append(f"Unsupported kaze-edge cpu_abi_version={abi_v!r} (expected 1)")
                if ctx_b is not None and (isinstance(ctx_b, bool) or ctx_b != 112):
                    c_errors.append(f"Unsupported kaze-edge cpu_ctx_bytes={ctx_b!r} (expected 112)")
            contract_info["compatible"] = len(c_errors) == 0
            errors.extend(c_errors)
        else:
            contract_info["compatible"] = False
            errors.append(
                f"Runtime `{det.binary}` failed `contract --json` (rc={res.returncode}); requires control_plane_version >= {CONTROL_PLANE_MIN_VERSION}."
            )
    else:
        warnings.append(f"Runtime binary `{det.binary}` not found in PATH or {adapter.env_binary_var}.")

    # 2. Pre-create canonical lock inodes on primary repo
    lock_ids = [] if skip_gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1") else gpu_ids
    locks = ensure_lockfiles(main_repo, lock_ids, host_bench=True)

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

    # 5. Host platform, GPU & UMA fragmentation check
    host_info = _check_host_platform()
    ml = host_info.get("memlock", {})
    if ml.get("checked") and not ml.get("unlimited") and int(ml.get("soft_bytes", 0)) < 64 * 1024 * 1024:
        warnings.append(
            f"Low `ulimit -l` ({int(ml.get('soft_bytes', 0)) // (1024 * 1024)} MiB); "
            "Pin-After-Fill (`cuMemHostRegister`) bypasses `mlock`, but `io_uring`/pinned tests may benefit from higher memlock limits."
        )

    gpu_info: dict[str, Any] = {"skipped": skip_gpu}
    if not skip_gpu:
        gpu_info = query_gpu_processes(gpu_ids)
        if gpu_info.get("ok") and gpu_info.get("processes"):
            warnings.append(f"Active external GPU processes detected: {len(gpu_info['processes'])}")

    is_uma = _detect_is_uma(machine_toml, hw_profile_json, skip_gpu, gpu_id=(gpu_ids[0] if gpu_ids else None))
    uma_info = _check_uma_fragmentation(is_uma=is_uma)
    if uma_info.get("warning"):
        warnings.append(str(uma_info["warning"]))

    anchor_dir = kaze_dir / "anchor"
    anchor_exists = anchor_dir.is_dir() and any(anchor_dir.iterdir())

    return {
        "ok": len(errors) == 0,
        "main_repo": str(main_repo),
        "detection": det.to_dict(),
        "contract": contract_info,
        "git": git_info,
        "host": host_info,
        "venv_python": str(venv_py) if venv_py.is_file() else None,
        "machine_toml": str(machine_toml) if machine_toml.is_file() else None,
        "hw_profile_json": str(hw_profile_json) if hw_profile_json.is_file() else None,
        "anchor_exists": anchor_exists,
        "locks": [str(p) for p in locks],
        "gpu": gpu_info,
        "uma_2mib": uma_info,
        "errors": errors,
        "warnings": warnings,
    }
