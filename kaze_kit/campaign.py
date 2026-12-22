"""Runner-agnostic campaign ledger, Trusted-Main transactional land & Ralph Epoch handoff.

Zero tmux, zero worker daemon, zero 429 log-scraping:
  - Run-ID scoped `.kaze/optimize/runs/<run-id>/` + atomic `current` pointer.
  - Dedicated short-held `state.lock` protecting ALL `state.json` RMW & `events.jsonl` writes,
    separate from long-held `land.lock` so concurrent `submit`/`prepare-lane`/`handoff` never clobber.
  - Pre-merge `pending_land` WAL + atomic `ref_bundle` staging (`.complete` marker) so SIGKILL/OOM
    between `git merge --ff-only` and `state.json` update self-heals cleanly on next `status`/`land`.
  - Strict Anti-Goodhart enforcement: read-only `--dry-run`, diff-level rejection on protected paths
    and out-of-ownership edits, symlink rejection, pre-build commit (never `git add -A` after
    running untrusted `build.py`/`gen.py`), `.kaze/anchor/` SHA-256 verification, neutral-warm cap.
  - Strict `explore/<topic>` and `integrate/<combo>` worktree isolation + attempt logging.
"""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any, Iterator

from . import ANCHOR_SUBDIR, KAZE_DIR, LOCK_SUBDIR, MACHINE_FILE
from .adapters import detect_runtime, get_adapter
from .gate import repo_python, run_g0_static, run_g2_fast_correctness, run_g3_g4_abba, validate_edge_workload
from .lock import (
    _acquire_one,
    _pid_alive,
    _release_one,
    ensure_lockfiles,
    format_gpu_spec,
    parse_gpu_ids,
    resolve_main_repo,
    strip_lease_env,
    visible_gpu_selectors,
)
from .profile import SIMD_BASE_FAMILY, audit_cpu_so_file, audit_ptxas_and_sass

# Protected harness, workload & build-infrastructure paths that optimization lanes cannot silently edit.
TRUSTED_MAIN_PATHS = (
    "workloads",
    "scripts/check.py",
    "scripts/_common.py",
    "scripts/build.py",
    "scripts/gen.py",
    "tests/invariants",
    "tests/e2e",
    "tests/unit",
    "tests/scripts",
    ".gitignore",
)

MICRO_PHASE_LOCKED_FILES = frozenset({"model.toml", "precision.toml"})
MAX_CONSECUTIVE_NEUTRAL_WARM = 1
MAX_CUMULATIVE_REGRESS_PCT = -1.5
MAX_KEPT_BUNDLES = 3

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc(ts: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc


def _git_identity_args(main_repo: Path) -> list[str]:
    name = _git(main_repo, "config", "--get", "user.name", check=False).stdout.strip() or "Kaze Campaign"
    email = _git(main_repo, "config", "--get", "user.email", check=False).stdout.strip() or "kaze@local"
    return ["-c", f"user.name={name}", "-c", f"user.email={email}", "-c", "commit.gpgsign=false"]


@contextmanager
def _named_lock(repo: Path, filename: str, nonblocking: bool = False) -> Iterator[Path]:
    main_repo = resolve_main_repo(repo)
    lock_path = main_repo / KAZE_DIR / LOCK_SUBDIR / filename
    timeout = 0.0 if nonblocking else None
    try:
        fd = _acquire_one(lock_path, timeout_s=timeout)
    except TimeoutError as exc:
        raise BlockingIOError(str(exc)) from exc
    try:
        yield lock_path
    finally:
        _release_one(fd)


@contextmanager
def _land_lock(repo: Path, nonblocking: bool = False) -> Iterator[Path]:
    with _named_lock(repo, "land.lock", nonblocking=nonblocking) as p:
        yield p


@contextmanager
def _state_lock(repo: Path, nonblocking: bool = False) -> Iterator[Path]:
    with _named_lock(repo, "state.lock", nonblocking=nonblocking) as p:
        yield p


def _opt_root(repo: Path) -> Path:
    return resolve_main_repo(repo) / KAZE_DIR / "optimize"


def resolve_run_dir(repo: Path, run_id: str | None = None) -> Path:
    opt = _opt_root(repo)
    if run_id:
        return opt / "runs" / run_id
    pointer = opt / "CURRENT_RUN"
    if pointer.is_file():
        rid = pointer.read_text(encoding="utf-8").strip()
        if rid:
            cand = opt / "runs" / rid
            if cand.is_dir():
                return cand
    cur = opt / "current"
    if cur.is_symlink() or cur.is_dir():
        return cur.resolve()
    raise FileNotFoundError(f"No active optimization campaign under {opt}. Run `kaze-kit campaign init` first.")


def _rmtree_force(path: Path) -> None:
    """Cross-platform `shutil.rmtree` handling Windows read-only `.git/objects/*` files."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return

    def _clear_ro(func: Any, fpath: str, _exc: Any) -> None:
        try:
            os.chmod(fpath, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(fpath)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_ro)
    else:
        shutil.rmtree(path, onerror=_clear_ro)


def _set_pointer(parent: Path, link_name: str, marker_name: str, marker_val: str, link_target: str | None = None) -> None:
    parent.mkdir(parents=True, exist_ok=True)
    # Atomic marker file update
    marker = parent / marker_name
    fd, tmp_name = tempfile.mkstemp(dir=str(parent), prefix=f".{marker_name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(marker_val + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, marker)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    link = parent / link_name
    target = link_target or marker_val
    try:
        tmp_link = parent / f".{link_name}.{os.getpid()}.tmp"
        if tmp_link.is_symlink() or tmp_link.is_file():
            tmp_link.unlink()
        tmp_link.symlink_to(target, target_is_directory=True)
        os.replace(tmp_link, link)
    except OSError:
        pass


def _snapshot_anchor_hashes(anchor_dir: Path) -> dict[str, str]:
    """Compute SHA-256 inventory of `.kaze/anchor/` files to detect mid-campaign tampering."""
    if not anchor_dir.is_dir():
        return {}
    out: dict[str, str] = {}
    for p in sorted(anchor_dir.rglob("*")):
        if p.is_file() and not p.is_symlink():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            out[p.relative_to(anchor_dir).as_posix()] = h.hexdigest()
    return out


def _verify_anchor_integrity(anchor_dir: Path, expected: dict[str, str]) -> None:
    if not expected:
        return
    current = _snapshot_anchor_hashes(anchor_dir)
    if current != expected:
        raise RuntimeError("anchor_tampered: `.kaze/anchor/` checksums diverged from campaign baseline")


def _detect_host_gpu_arch(gpu_id: int = 0) -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", visible_gpu_selectors([gpu_id])[0], "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                cap = line.strip()
                if "." in cap:
                    parts = cap.split(".", 1)
                    if parts[0].isdigit() and parts[1].isdigit():
                        return f"sm_{parts[0]}{parts[1]}"
    except Exception:
        pass
    return None


def _resolve_target_key(
    repo: Path, runtime: str, model_meta: dict[str, Any], gpu_ids: list[int] | None = None,
) -> str:
    targets = model_meta.get("targets", {})
    if runtime == "kaze-edge":
        from .doctor import _probe_cpu_isa

        g = str(targets.get("default_gpu_arch") or "").strip()
        c = str(targets.get("default_cpu_isa") or "").strip()
        machine = resolve_main_repo(repo) / KAZE_DIR / MACHINE_FILE
        if machine.is_file():
            m = tomllib.loads(machine.read_text(encoding="utf-8"))
            primary = m.get("gpu", {})
            if gpu_ids:
                inventory = {primary.get("index", 0): primary}
                inventory.update({item["index"]: item for item in m.get("gpus", [])})
                for ordinal in gpu_ids:
                    if not inventory.get(ordinal, {}).get("sm"):
                        raise ValueError(f"machine.toml lacks a calibrated SM for GPU {ordinal}")
                primary = inventory[gpu_ids[0]]
            g = str(primary.get("sm") or "").strip() or g
            c = str(m.get("host", {}).get("isa") or "").strip() or c
        elif gpu_ids and len(gpu_ids) > 1:
            raise ValueError("A multi-GPU edge campaign requires an ordered machine.toml inventory")
        if not g:
            g = _detect_host_gpu_arch((gpu_ids or [0])[0])
        if not g:
            raise ValueError("No GPU architecture found. Calibrate the hardware or set targets.default_gpu_arch")
        if not c:
            c = _probe_cpu_isa()[0] or "scalar"
        return f"{g}-{c}"
    arch = str(targets.get("default_arch") or "").strip() or _detect_host_gpu_arch((gpu_ids or [0])[0])
    if not arch:
        raise ValueError("No GPU architecture found. Set targets.default_arch in model.toml")
    return arch


def _normalize_repo_rel_path(raw: str) -> str | None:
    """Strictly normalize a repo-relative POSIX path without stripping dotfile prefixes (e.g. `.gitignore`)."""
    s = raw.strip().replace("\\", "/")
    if not s or "\x00" in s or s.startswith("/"):
        return None
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or s in (".", ".."):
        return None
    norm = posixpath.normpath(s)
    if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
        return None
    return norm


def _is_protected_path(rel_posix: str) -> bool:
    norm = _normalize_repo_rel_path(rel_posix)
    if norm is None:
        return True  # Fail closed on traversal / absolute / malformed paths
    for prot in TRUSTED_MAIN_PATHS:
        p = prot.rstrip("/")
        if norm == p or norm.startswith(p + "/"):
            return True
    return False


def _paths_overlap(path_a: str, path_b: str) -> bool:
    a = _normalize_repo_rel_path(path_a)
    b = _normalize_repo_rel_path(path_b)
    if not a or not b:
        return False
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _path_matches_owned(rel_posix: str, owned_files: list[str]) -> bool:
    norm = _normalize_repo_rel_path(rel_posix)
    if norm is None:
        return False
    for own in owned_files:
        o = _normalize_repo_rel_path(own)
        if o and (norm == o or norm.startswith(o + "/")):
            return True
    return False


_REQUIRE_SIMD_BASE_FAMILY: dict[str, str] = SIMD_BASE_FAMILY


def recommended_max_gpu_lanes(
    gpu_count: int,
    macro_phase: bool = False,
    top_op_share_pct: float = 0.0,
    median_land_min: float = 3.0,
) -> int:
    """First-principles dynamic concurrency law from M/D/1 queueing physics."""
    # Phase 1 (Macro LHF) is strictly single-lane regardless of GPU count (global graph/dtype refactors).
    if macro_phase:
        return 1
    if gpu_count >= 2:
        return gpu_count
    if top_op_share_pct >= 30.0 or median_land_min > 10.0:
        return 1
    if median_land_min <= 4.0:
        return 2
    return 1


def _recompute_median_land_min(run_dir: Path, fallback: float = 3.0) -> float:
    land_durs = [
        float(e["duration_s"]) / 60.0
        for e in read_jsonl(run_dir / "events.jsonl")
        if e.get("event") in ("land_pass", "land_reject") and isinstance(e.get("duration_s"), (int, float))
    ]
    return round(statistics.median(land_durs[-10:]), 2) if land_durs else fallback


def _prune_old_bundles(run_dir: Path, baseline_sha: str, main_sha: str) -> None:
    bundles_dir = run_dir / "bundles"
    if not bundles_dir.is_dir():
        return
    keep = {baseline_sha[:12], main_sha[:12], "current", "CURRENT_BUNDLE"}
    cand_dirs = [
        p
        for p in bundles_dir.iterdir()
        if p.is_dir() and not p.is_symlink() and p.name not in keep and not p.name.startswith("cand_") and not p.name.startswith(".tmp_")
    ]
    cand_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in cand_dirs[MAX_KEPT_BUNDLES:]:
        try:
            _rmtree_force(stale)
        except OSError:
            pass


def init_campaign(
    repo: Path,
    gpu: str = "0",
    hours: float = 8.0,
    profile: str | None = None,
    weights: list[str] | None = None,
    serve_workload: str = "workloads/serve.toml",
    guard_workload: str = "workloads/guard.toml",
    run_id: str | None = None,
    runtime_override: str | None = None,
    kl_limit: float | None = None,
) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    det = detect_runtime(repo, runtime_override=runtime_override)
    if det.runtime == "kaze-edge":
        for path in (serve_workload, guard_workload):
            validate_edge_workload(repo / path)
    gpu_ids = parse_gpu_ids(gpu)
    ensure_lockfiles(repo, gpu_ids, host_bench=True)

    status_out = _git(repo, "status", "--porcelain").stdout.strip()
    if status_out:
        raise RuntimeError("Repository working tree must be clean before `campaign init`.")
    head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch == "HEAD":
        raise RuntimeError("Detached HEAD is not supported for `campaign init`; checkout a branch first.")

    eff_profile = profile or ("default" if det.runtime == "kaze-edge" else "serve")
    target_key = _resolve_target_key(repo, det.runtime, det.model_meta, gpu_ids)
    rid = run_id or dt.datetime.now(dt.timezone.utc).strftime("opt-%Y%m%d-%H%M%S")
    run_dir = _opt_root(repo) / "runs" / rid
    for sub in ("bundles", "lanes", "wip", "logs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    anchor_dir = repo / KAZE_DIR / ANCHOR_SUBDIR
    config = {
        "run_id": rid,
        "created_at": utc_now(),
        "runtime": det.runtime,
        "binary": det.binary,
        "target_key": target_key,
        "branch": branch,
        "profile": eff_profile,
        "gpu_ids": gpu_ids,
        "budget_hours": hours,
        "weights": [str((repo / Path(w).expanduser()).resolve()) for w in weights or []],
        "serve_workload": serve_workload,
        "guard_workload": guard_workload,
        "anchor_dir": str(anchor_dir),
        "anchor_hashes": _snapshot_anchor_hashes(anchor_dir),
        "kl_limit": kl_limit,
    }
    state = {
        "run_id": rid,
        "status": "running",
        "phase": "macro_lhf",
        "macro_lhf_audited": False,
        "main_sha": head_sha,
        "baseline_sha": head_sha,
        "epoch": 1,
        "epoch_start_landed_count": 0,
        "consecutive_empty_epochs": 0,
        "consecutive_neutral_warm": 0,
        "cumulative_serve_factor": 1.0,
        "landed_count": 0,
        "rejected_count": 0,
        "median_land_min": 3.0,
        "pending_land": None,
        "lanes": {},
        "queue": [],
        "updated_at": utc_now(),
    }
    with _state_lock(repo):
        atomic_write_json(run_dir / "config.json", config)
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(
            run_dir / "events.jsonl",
            {"ts": utc_now(), "event": "init", "run_id": rid, "main_sha": head_sha, "runtime": det.runtime},
        )
        (run_dir / "HISTORY.md").write_text(
            f"# Optimization History ({rid})\n\n"
            f"- Baseline: `{head_sha[:12]}` (`{det.runtime}` / `{target_key}` / `{eff_profile}`)\n\n"
            "| # | SHA | Lane | Summary | Serve Delta | Guard Delta | Duration | Flags | Status |\n"
            "| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |\n",
            encoding="utf-8",
        )
        _set_pointer(_opt_root(repo), "current", "CURRENT_RUN", rid, link_target=f"runs/{rid}")
    return {"run_dir": str(run_dir), "config": config, "state": state}


def record_macro_audit(repo: Path, summary: str, run_id: str | None = None) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        state["macro_lhf_audited"] = True
        state["macro_lhf_summary"] = summary
        state["phase"] = "micro_sol"
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(run_dir / "events.jsonl", {"ts": utc_now(), "event": "macro_lhf_audit", "summary": summary})
    return state


def prepare_lane(
    repo: Path,
    lane: str,
    engine: str = "gpu",
    owned_files: list[str] | None = None,
    brief_text: str = "",
    top_op_share_pct: float = 0.0,
    force: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Create an isolated `git clone --shared` lane enforcing concurrency, GPU binding & file disjointness."""
    if not SLUG_RE.match(lane):
        raise ValueError(f"Invalid lane name `{lane}`: must match {SLUG_RE.pattern}")
    if engine not in ("gpu", "cpu"):
        raise ValueError("engine must be 'gpu' or 'cpu'")

    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))

        active_lanes = {k: v for k, v in state["lanes"].items() if v.get("status") == "active"}
        if lane in active_lanes:
            raise RuntimeError(f"Lane `{lane}` is already active.")

        if not force:
            if state.get("phase") == "macro_lhf" and len(active_lanes) >= 1:
                raise RuntimeError("Phase 1 (macro_lhf) enforces strictly 1 active lane at a time.")
            if engine == "cpu":
                active_cpu = sum(1 for v in active_lanes.values() if v.get("engine") == "cpu")
                if active_cpu >= 1:
                    raise RuntimeError("Dynamic concurrency cap reached: at most 1 concurrent CPU lane allowed.")
            else:
                max_gpu = recommended_max_gpu_lanes(
                    gpu_count=len(config.get("gpu_ids", [0])),
                    macro_phase=(state.get("phase") == "macro_lhf"),
                    top_op_share_pct=top_op_share_pct,
                    median_land_min=float(state.get("median_land_min", 3.0)),
                )
                active_gpu = sum(1 for v in active_lanes.values() if v.get("engine") == "gpu")
                if active_gpu >= max_gpu:
                    raise RuntimeError(
                        f"Dynamic concurrency cap reached: active_gpu_lanes={active_gpu} >= allowed {max_gpu} "
                        f"(phase={state.get('phase')}, top_op_share={top_op_share_pct}%, "
                        f"median_land_min={state.get('median_land_min')}). Pass --force only if justified."
                    )

        req_files_set: set[str] = set()
        for raw_f in (owned_files or []):
            if not str(raw_f).strip():
                continue
            norm_f = _normalize_repo_rel_path(str(raw_f))
            if norm_f is None:
                raise RuntimeError(f"Invalid ownership path `{raw_f}` (must be a clean repo-relative path).")
            req_files_set.add(norm_f)
        req_files = sorted(req_files_set)
        if state.get("phase") == "micro_sol" and not req_files:
            raise RuntimeError(
                "Micro-SOL lanes must declare explicit `--own <path>` ownership (prevents unowned lanes from overwriting sibling lanes)."
            )
        for f in req_files:
            if _is_protected_path(f) or any(_paths_overlap(f, prot) for prot in TRUSTED_MAIN_PATHS):
                raise RuntimeError(f"Cannot grant ownership of protected Trusted-Main path `{f}`.")
        for other_name, other in active_lanes.items():
            other_owned = list(other.get("owned_files", []))
            overlap = sorted({f for f in req_files if any(_paths_overlap(f, o) for o in other_owned)})
            if overlap:
                raise RuntimeError(
                    f"File ownership conflict with active lane `{other_name}`: {overlap}. "
                    "Keep concurrent lanes strictly file-disjoint (use modular scripts/gen/ops_*.py)."
                )

        # Bind least-used GPU ordinal from campaign gpu_ids for GPU lanes
        gpu_ids = config.get("gpu_ids", [0])
        bound_gpu: int | None = None
        if engine == "gpu" and gpu_ids:
            usage = {g: 0 for g in gpu_ids}
            for v in active_lanes.values():
                if v.get("engine") == "gpu" and v.get("gpu") in usage:
                    usage[v["gpu"]] += 1
            bound_gpu = min(gpu_ids, key=usage.__getitem__)

        lane_dir = run_dir / "lanes" / lane
        lane_repo = lane_dir / "repo"
        if lane_repo.exists():
            _rmtree_force(lane_repo)
        lane_dir.mkdir(parents=True, exist_ok=True)
        _git(repo, "clone", "--shared", "--no-checkout", str(repo), str(lane_repo))
        _git(lane_repo, "checkout", "-q", state["main_sha"])

        brief_path = lane_dir / "brief.md"
        brief_path.write_text(
            brief_text
            or f"# Lane `{lane}` ({engine})\n\n"
            f"- Base SHA: `{state['main_sha']}`\n"
            f"- Bound GPU: `{bound_gpu}`\n"
            f"- Owned files: {req_files}\n",
            encoding="utf-8",
        )

        state["lanes"][lane] = {
            "status": "active",
            "engine": engine,
            "gpu": bound_gpu,
            "base_sha": state["main_sha"],
            "last_landed_sha": state["main_sha"],
            "owned_files": req_files,
            "repo": str(lane_repo),
            "created_at": utc_now(),
        }
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(
            run_dir / "events.jsonl",
            {"ts": utc_now(), "event": "prepare_lane", "lane": lane, "engine": engine, "gpu": bound_gpu, "owned_files": req_files},
        )
    return {"lane": lane, "lane_repo": str(lane_repo), "gpu": bound_gpu, "brief": str(brief_path), "base_sha": state["main_sha"]}


def sync_lane(repo: Path, lane: str, run_id: str | None = None) -> dict[str, Any]:
    """Reset/fast-forward an active lane repo cleanly to current `state['main_sha']`."""
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        if lane not in state["lanes"]:
            raise RuntimeError(f"Unknown lane `{lane}`")
        linfo = state["lanes"][lane]
        lrepo = Path(linfo["repo"])
        if not lrepo.is_dir():
            raise RuntimeError(f"Lane repo missing: {lrepo}")
        target_sha = state["main_sha"]
        _git(lrepo, "fetch", "-q", str(repo), target_sha)
        _git(lrepo, "checkout", "-q", "--detach", target_sha)
        _git(lrepo, "clean", "-fdq")
        linfo["base_sha"] = target_sha
        linfo["last_landed_sha"] = target_sha
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(run_dir / "events.jsonl", {"ts": utc_now(), "event": "sync_lane", "lane": lane, "sha": target_sha})
    return {"lane": lane, "synced_sha": target_sha}


def set_lane_status(repo: Path, lane: str, status: str, reason: str = "", run_id: str | None = None) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        if lane not in state["lanes"]:
            raise RuntimeError(f"Unknown lane `{lane}`")
        state["lanes"][lane]["status"] = status
        state["lanes"][lane]["closed_reason"] = reason
        state["lanes"][lane]["closed_at"] = utc_now()
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(run_dir / "events.jsonl", {"ts": utc_now(), "event": f"lane_{status}", "lane": lane, "reason": reason})
        return dict(state["lanes"][lane])


def stop_campaign(repo: Path, converged: bool = False, reason: str = "", run_id: str | None = None) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        for info in state["lanes"].values():
            if info.get("status") == "active":
                info["status"] = "retired"
                info["closed_at"] = utc_now()
        state["status"] = "converged" if converged else "stopped"
        state["stop_reason"] = reason or ("roofline_converged" if converged else "manual_stop")
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(
            run_dir / "events.jsonl",
            {"ts": utc_now(), "event": "stop", "status": state["status"], "reason": state["stop_reason"]},
        )
        return state


def resume_campaign(repo: Path, run_id: str | None = None) -> dict[str, Any]:
    """Resume a `paused_quota` campaign cleanly without resetting landed history or epoch counter."""
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        if state.get("status") not in ("paused_quota", "stopped"):
            raise RuntimeError(f"Cannot resume campaign in status `{state.get('status')}`.")
        prev = state["status"]
        state["status"] = "running"
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(run_dir / "events.jsonl", {"ts": utc_now(), "event": "resume", "from_status": prev})
        return state


def record_attempt(
    repo: Path,
    op: str,
    hypothesis: str,
    outcome: str,
    reason: str,
    delta_pct: float | None = None,
    commit_sha: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Append to deterministic Dead-Ends & Hypothesis Ledger (`attempts.jsonl`)."""
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    entry = {
        "ts": utc_now(),
        "op": op,
        "hypothesis": hypothesis,
        "outcome": outcome,
        "reason": reason,
        "delta_pct": delta_pct,
        "commit_sha": commit_sha,
    }
    with _state_lock(repo):
        append_jsonl(run_dir / "attempts.jsonl", entry)
    return entry


def submit_commit(
    repo: Path,
    lane: str,
    sha: str,
    summary: str,
    allow_neutral_warm: bool = False,
    logits_first: bool | None = None,
    skip_span: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        if lane not in state["lanes"]:
            raise RuntimeError(f"Unknown lane `{lane}`")
        if state["lanes"][lane].get("status") != "active":
            raise RuntimeError(f"Lane `{lane}` is not active (status={state['lanes'][lane].get('status')}).")
        lane_repo = Path(state["lanes"][lane].get("repo", ""))
        resolved_sha = sha
        if lane_repo.is_dir():
            resolved_sha = _git(lane_repo, "rev-parse", "--verify", f"{sha}^{{commit}}").stdout.strip()
        item = {
            "id": f"sub-{time.time_ns()}-{resolved_sha[:8]}",
            "lane": lane,
            "sha": resolved_sha,
            "summary": summary,
            "allow_neutral_warm": allow_neutral_warm,
            "logits_first": logits_first,
            "skip_span": skip_span,
            "submitted_at": utc_now(),
            "status": "queued",
        }
        state["queue"].append(item)
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(run_dir / "events.jsonl", {"ts": utc_now(), "event": "submit", **item})
    return item


def _check_kernels_toml_integrity(main_repo: Path, scratch: Path) -> None:
    """Ensure candidate edits to `kernels.toml` never weaken `[toolchain]`, compiler/ISA flags, or static-audit rules."""
    new_p = scratch / "kernels.toml"
    if main_repo.resolve() == scratch.resolve():
        head_proc = _git(scratch, "show", "HEAD:kernels.toml", check=False)
        if head_proc.returncode != 0:
            return
        old_text = head_proc.stdout
    else:
        old_p = main_repo / "kernels.toml"
        if not old_p.is_file():
            return
        old_text = old_p.read_text(encoding="utf-8")
    if not new_p.is_file():
        raise RuntimeError("protected_kernels_toml_deleted")
    old_d = tomllib.loads(old_text)
    new_d = tomllib.loads(new_p.read_text(encoding="utf-8"))
    if old_d.get("toolchain") != new_d.get("toolchain"):
        raise RuntimeError("protected_kernels_toml_toolchain_modified")
    for section, keys in (
        ("cuda_flags", ("common", "forbidden_sass", "arch_overrides")),
        ("cpu_flags", ("common", "isa", "forbidden_isa")),
    ):
        old_sec = old_d.get(section, {})
        new_sec = new_d.get(section, {})
        for k in keys:
            if old_sec.get(k) != new_sec.get(k):
                raise RuntimeError(f"protected_kernels_toml_modified:{section}.{k}")
    for grp in ("kernels", "cuda_kernels", "cpu_kernels"):
        old_g = old_d.get(grp, {})
        new_g = new_d.get(grp, {})
        for kname, old_spec in old_g.items():
            if not isinstance(old_spec, dict):
                continue
            new_spec = new_g.get(kname, {})
            for field in ("forbidden_sass", "expected_isa", "require_simd"):
                if field in old_spec:
                    if not isinstance(new_spec, dict) or new_spec.get(field) != old_spec.get(field):
                        raise RuntimeError(f"protected_kernel_audit_field_modified:{grp}.{kname}.{field}")


def _validate_staged_diff(
    main_repo: Path,
    scratch: Path,
    owned_files: list[str],
    phase: str,
    allow_test_edit: bool,
    other_active_owned: list[str] | None = None,
) -> list[str]:
    """Fail-closed Anti-Goodhart inspection of staged candidate diff before building or committing."""
    # `--no-renames -z` eliminates Git rename-detection (`R080\told\tnew`) and C-quoting bypasses!
    raw_out = _git(scratch, "diff", "--cached", "--raw", "--no-renames", "-z").stdout
    tokens = raw_out.split("\x00")
    changed: list[str] = []
    idx = 0
    while idx < len(tokens):
        meta = tokens[idx]
        idx += 1
        if not meta:
            continue
        if idx >= len(tokens):
            raise RuntimeError("malformed_git_diff_raw_record")
        path_raw = tokens[idx]
        idx += 1
        modes = meta.lstrip(":").split()
        if len(modes) >= 2:
            if modes[0] == "120000" or modes[1] == "120000":
                raise RuntimeError(f"symlink_forbidden_in_candidate:{path_raw}")
            if modes[0] == "160000" or modes[1] == "160000":
                raise RuntimeError(f"gitlink_forbidden_in_candidate:{path_raw}")
        norm = _normalize_repo_rel_path(path_raw)
        if norm is None:
            raise RuntimeError(f"invalid_path_in_candidate:{path_raw}")
        changed.append(norm)

    if not changed:
        raise RuntimeError("empty_diff")

    if not allow_test_edit:
        bad_prot = [f for f in changed if _is_protected_path(f)]
        if bad_prot:
            raise RuntimeError(f"protected_path_modified:{','.join(bad_prot)}")

    if owned_files:
        bad_own = [f for f in changed if not _path_matches_owned(f, owned_files)]
        if bad_own:
            raise RuntimeError(f"unowned_file_modified:{','.join(bad_own)}")
    elif other_active_owned:
        bad_conflict = [f for f in changed if any(_paths_overlap(f, o) for o in other_active_owned)]
        if bad_conflict:
            raise RuntimeError(f"conflict_with_other_lane_owned_files:{','.join(bad_conflict)}")

    # Enforce kernels.toml toolchain/flag/audit integrity across ALL phases (including macro_lhf).
    if "kernels.toml" in changed:
        _check_kernels_toml_integrity(main_repo, scratch)

    if phase == "micro_sol":
        bad_cfg = [f for f in changed if f in MICRO_PHASE_LOCKED_FILES]
        if bad_cfg:
            raise RuntimeError(f"micro_phase_locked_config:{','.join(bad_cfg)}")

    return changed


def _build_and_gen_bundle(
    work_repo: Path,
    main_repo: Path,
    config: dict[str, Any],
    dest_bundle: Path,
    run_static_audit: bool = False,
) -> tuple[Path, Path]:
    """Build kernels + generate manifest inside `work_repo`, atomically snapshot bundle with `.complete`."""
    py = repo_python(main_repo)
    runtime = config["runtime"]
    target_key = config["target_key"]
    profile = config["profile"]
    machine = main_repo / KAZE_DIR / MACHINE_FILE

    build_cmd = [py, "scripts/build.py"]
    gen_cmd = [py, "scripts/gen.py", "--profile", profile]
    if runtime == "kaze-edge":
        device_args = ["--gpu", format_gpu_spec(config["gpu_ids"])]
        if machine.is_file():
            device_args += ["--machine", str(machine)]
        build_cmd += device_args
        gen_cmd += device_args

    # 1. Run `build.py` FIRST and statically audit compiled `.cubin`/`.ptxas.log`/`.sass` & `.so`
    #    BEFORE invoking `gen.py` (which imports candidate-owned `scripts/gen/ops_*.py`).
    proc_build = subprocess.run(
        build_cmd,
        cwd=str(work_repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=600,
    )
    if proc_build.returncode != 0:
        raise RuntimeError(f"build.py_failed_rc_{proc_build.returncode}:{(proc_build.stderr or proc_build.stdout)[-400:]}")

    src_manifest = work_repo / "artifacts" / "manifests" / target_key / f"{profile}.json"
    src_kernels = work_repo / "artifacts" / "kernels" / target_key

    if run_static_audit:
        ptxas_dir = work_repo / "build" / target_key
        kt_cfg: dict[str, Any] = {}
        # Read candidate `kernels.toml` (already verified against Trusted-Main integrity rules)
        # so newly added CPU kernels' audit declarations are also enforced.
        kt_path = work_repo / "kernels.toml" if (work_repo / "kernels.toml").is_file() else (main_repo / "kernels.toml")
        if kt_path.is_file():
            kt_cfg = tomllib.loads(kt_path.read_text(encoding="utf-8"))
        fs_map = kt_cfg.get("cuda_flags", {}).get("forbidden_sass", {})
        cubins = sorted(src_kernels.rglob("*.cubin")) if src_kernels.is_dir() else []
        logs = sorted(ptxas_dir.rglob("*.ptxas.log")) if ptxas_dir.is_dir() else []
        for cubin in cubins:
            log = ptxas_dir / cubin.relative_to(src_kernels).with_suffix(".ptxas.log")
            if not log.is_file() and (runtime == "kaze-edge" or ptxas_dir.is_dir()):
                raise RuntimeError(f"static_audit_failed:missing_ptxas_logs_for_cubins:{cubin.name}")
        for log_p in logs:
            g_arch = target_key.split("-", 1)[0] if log_p.parent == ptxas_dir else log_p.parent.name
            forbid_pats = list(fs_map.get(g_arch) or fs_map.get(g_arch.rstrip("af")) or [])
            sass_p = log_p.with_name(log_p.name.removesuffix(".ptxas.log") + ".sass")
            if forbid_pats and not sass_p.is_file():
                raise RuntimeError(f"static_audit_failed:missing_sass:{log_p.relative_to(ptxas_dir)}")
            sass_txt = sass_p.read_text(encoding="utf-8", errors="replace") if sass_p.is_file() else ""
            audit = audit_ptxas_and_sass(
                ptxas_log=log_p.read_text(encoding="utf-8", errors="replace"),
                sass_text=sass_txt,
                forbidden_sass=forbid_pats or None,
            )
            if not audit["pass"]:
                raise RuntimeError(f"static_audit_failed:{log_p.name}:{audit['violations'][0]['code']}")
        if runtime == "kaze-edge" and src_kernels.is_dir():
            so_files = sorted(src_kernels.glob("*.so"))
            if so_files:
                if not shutil.which("nm") or not shutil.which("objdump"):
                    raise RuntimeError("static_audit_cpu_failed:missing_nm_or_objdump")
                c_isa = target_key.split("-", 1)[1] if "-" in target_key else None
                cpu_kernels_cfg = kt_cfg.get("cpu_kernels", {}) if isinstance(kt_cfg, dict) else {}
                cpu_forbid_map = kt_cfg.get("cpu_flags", {}).get("forbidden_isa", {}) if isinstance(kt_cfg, dict) else {}
                default_forbid_isa: list[str] = list(cpu_forbid_map.get(c_isa or "", []))
                # Prevent SIGILL on non-AVX512 x86_64 targets even when forbidden_isa is not explicitly configured.
                if c_isa in ("scalar", "avx2", "avx_vnni") and not default_forbid_isa:
                    default_forbid_isa = [r"\bzmm\d+\b"]
                for so_p in so_files:
                    kspec = cpu_kernels_cfg.get(so_p.stem, {})
                    # Enforce ABI export + zero heap/thread leaks + forbidden_isa on every .so;
                    # explicit `expected_isa` stays strict, while `require_simd = true` checks the
                    # base SIMD vector family (so float/BF16 kernels don't falsely demand INT8 VNNI).
                    req_isa = str(kspec.get("expected_isa", "")).strip() or None
                    if req_isa is None and kspec.get("require_simd") is True and c_isa and c_isa != "scalar":
                        req_isa = _REQUIRE_SIMD_BASE_FAMILY.get(c_isa, c_isa)
                    cpu_audit = audit_cpu_so_file(so_p, expected_isa=req_isa, forbidden_isa=default_forbid_isa or None)
                    if not cpu_audit["pass"]:
                        raise RuntimeError(f"static_audit_cpu_failed:{so_p.name}:{cpu_audit['violations'][0]['code']}")

    # 2. Run `gen.py` AFTER static audit completes.
    proc_gen = subprocess.run(
        gen_cmd,
        cwd=str(work_repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=600,
    )
    if proc_gen.returncode != 0:
        raise RuntimeError(f"gen.py_failed_rc_{proc_gen.returncode}:{(proc_gen.stderr or proc_gen.stdout)[-400:]}")

    if not src_manifest.is_file():
        raise RuntimeError(f"missing_generated_manifest:{src_manifest}")

    # Atomic stage -> rename so crashed builds never leave a half-populated `ref_bundle`
    stage = dest_bundle.parent / f".tmp_{dest_bundle.name}_{os.getpid()}"
    if stage.exists():
        _rmtree_force(stage)
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_manifest, stage / "manifest.json")
    if src_kernels.is_dir():
        shutil.copytree(src_kernels, stage / "kernels")
    else:
        (stage / "kernels").mkdir(parents=True, exist_ok=True)
    (stage / ".complete").write_text(utc_now() + "\n", encoding="utf-8")

    if dest_bundle.exists():
        _rmtree_force(dest_bundle)
    os.replace(stage, dest_bundle)
    return dest_bundle / "manifest.json", dest_bundle / "kernels"


def _build_clean_ref_bundle(main_repo: Path, run_dir: Path, main_sha: str, config: dict[str, Any], dest_bundle: Path) -> tuple[Path, Path]:
    """Build `ref_bundle` inside an ephemeral clean clone of `main_sha` (never mutates main working tree)."""
    if (dest_bundle / "manifest.json").is_file() and (dest_bundle / ".complete").is_file():
        return dest_bundle / "manifest.json", dest_bundle / "kernels"
    ref_tmp = run_dir / f"ref_tmp_{os.getpid()}"
    try:
        if ref_tmp.exists():
            _rmtree_force(ref_tmp)
        _git(main_repo, "clone", "--shared", "--no-checkout", str(main_repo), str(ref_tmp))
        _git(ref_tmp, "checkout", "-q", main_sha)
        return _build_and_gen_bundle(ref_tmp, main_repo, config, dest_bundle, run_static_audit=False)
    finally:
        if ref_tmp.exists():
            try:
                _rmtree_force(ref_tmp)
            except OSError:
                pass


def _reconcile_unlocked(repo: Path, run_dir: Path) -> dict[str, Any]:
    """Recover crashed `land_tmp`, `pending_land` WAL (preserving matching cand bundle), stale `landing` items, and orphan bundles."""
    info = {"cleaned_abandoned_scratch": False, "healed_pending_land": False, "reset_stale_landing": 0}
    try:
        with _land_lock(repo, nonblocking=True):
            for pattern in ("land_tmp", "build_tmp*", "ref_tmp*"):
                for p in run_dir.glob(pattern):
                    if p.exists():
                        _rmtree_force(p)
                        info["cleaned_abandoned_scratch"] = True

            bundles_dir = run_dir / "bundles"
            with _state_lock(repo):
                state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                changed = False
                pending = state.get("pending_land")
                head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
                if isinstance(pending, dict):
                    if head_sha == pending.get("new_sha"):
                        # Crash happened right after `merge --ff-only`; promote matching bundle BEFORE orphan cleanup!
                        cand_sha = str(pending.get("cand_sha") or "")
                        cand_bundle_name = pending.get("cand_bundle")
                        cand_bundle_path: Path | None = None
                        if isinstance(cand_bundle_name, str) and cand_bundle_name and "/" not in cand_bundle_name and "\\" not in cand_bundle_name:
                            cp = bundles_dir / cand_bundle_name
                            if cp.is_dir() and (cp / ".complete").is_file():
                                cand_bundle_path = cp
                        if cand_bundle_path is None and cand_sha and bundles_dir.is_dir():
                            for cp in sorted(bundles_dir.glob(f"cand_{cand_sha[:12]}_*")):
                                if cp.is_dir() and (cp / ".complete").is_file():
                                    cand_bundle_path = cp
                                    break
                        if cand_bundle_path is not None:
                            final_bundle = bundles_dir / head_sha[:12]
                            if not (final_bundle / ".complete").is_file():
                                if final_bundle.exists():
                                    _rmtree_force(final_bundle)
                                os.replace(cand_bundle_path, final_bundle)
                                _set_pointer(bundles_dir, "current", "CURRENT_BUNDLE", head_sha[:12])
                                _prune_old_bundles(run_dir, str(state.get("baseline_sha", head_sha)), head_sha)

                        allow_nw = bool(pending.get("allow_neutral_warm", False))
                        state["main_sha"] = head_sha
                        state["landed_count"] = int(state.get("landed_count", 0)) + 1
                        state["consecutive_empty_epochs"] = 0
                        state["consecutive_neutral_warm"] = (
                            int(state.get("consecutive_neutral_warm", 0)) + 1 if allow_nw else 0
                        )
                        if isinstance(pending.get("new_cum_factor"), (int, float)) and not isinstance(pending.get("new_cum_factor"), bool):
                            state["cumulative_serve_factor"] = round(float(pending["new_cum_factor"]), 6)
                        lane = pending.get("lane")
                        if lane in state.get("lanes", {}):
                            state["lanes"][lane]["last_landed_sha"] = pending.get("cand_sha")
                        for q in state.get("queue", []):
                            if q.get("id") == pending.get("id"):
                                q["status"] = "landed"
                                q["landed_sha"] = head_sha
                                q.pop("landing_pid", None)

                        # Idempotently recover `events.jsonl` entry if missing.
                        ev_path = run_dir / "events.jsonl"
                        pid_id = pending.get("id")
                        already_logged = any(
                            e.get("event") == "land_pass" and e.get("id") == pid_id for e in read_jsonl(ev_path)
                        )
                        dur_s = float(pending.get("duration_s", 0.0) or 0.0)
                        serve_delta_val = (
                            float(pending["serve_delta_val"])
                            if isinstance(pending.get("serve_delta_val"), (int, float))
                            and not isinstance(pending.get("serve_delta_val"), bool)
                            else 0.0
                        )
                        if not already_logged:
                            append_jsonl(
                                ev_path,
                                {
                                    "ts": utc_now(),
                                    "event": "land_pass",
                                    "id": pid_id,
                                    "lane": lane,
                                    "sha": head_sha,
                                    "delta_pct": serve_delta_val,
                                    "duration_s": round(dur_s, 2),
                                    "allow_neutral_warm": allow_nw,
                                    "allow_test_edit": bool(pending.get("allow_test_edit", False)),
                                    "summary": str(pending.get("summary", "")),
                                    "wal_recovered": True,
                                },
                            )
                        state["median_land_min"] = _recompute_median_land_min(
                            run_dir, float(state.get("median_land_min", 3.0))
                        )

                        # Idempotently recover `HISTORY.md` row if missing.
                        hist_path = run_dir / "HISTORY.md"
                        hist_text = hist_path.read_text(encoding="utf-8", errors="replace") if hist_path.is_file() else ""
                        if f"`{head_sha[:10]}`" not in hist_text:
                            serve_delta_str = str(
                                pending.get("serve_delta_str")
                                or (
                                    f"{serve_delta_val:+.2f}%"
                                    if isinstance(pending.get("serve_delta_val"), (int, float))
                                    and not isinstance(pending.get("serve_delta_val"), bool)
                                    else "-"
                                )
                            )
                            guard_delta_str = str(pending.get("guard_delta_str") or "-")
                            flags_str = str(pending.get("flags_str") or ("neutral-warm" if allow_nw else "-"))
                            with hist_path.open("a", encoding="utf-8") as hfh:
                                hfh.write(
                                    f"| {state['landed_count']} | `{head_sha[:10]}` | `{lane}` | {pending.get('summary', '')} | "
                                    f"{serve_delta_str} | {guard_delta_str} | {dur_s:.1f}s | `{flags_str}` | LANDED |\n"
                                )
                        info["healed_pending_land"] = True
                    else:
                        for q in state.get("queue", []):
                            if q.get("id") == pending.get("id") and q.get("status") == "landing":
                                q["status"] = "queued"
                                q.pop("landing_pid", None)
                    state["pending_land"] = None
                    changed = True

                # Reset any dead `landing` items back to `queued` (we hold land.lock so none can be live)
                for q in state.get("queue", []):
                    if q.get("status") == "landing":
                        q["status"] = "queued"
                        q.pop("landing_pid", None)
                        info["reset_stale_landing"] += 1
                        changed = True
                if state.get("bg_land_pid") is not None and not _pid_alive(int(state.get("bg_land_pid") or 0)):
                    state.pop("bg_land_pid", None)
                    changed = True

                if changed:
                    state["updated_at"] = utc_now()
                    atomic_write_json(run_dir / "state.json", state)

            # Clean remaining orphan `cand_*` and `.tmp_*` bundles AFTER WAL promotion.
            if bundles_dir.is_dir():
                for p in list(bundles_dir.glob("cand_*")) + list(bundles_dir.glob(".tmp_*")):
                    _rmtree_force(p)
                    info["cleaned_abandoned_scratch"] = True
    except BlockingIOError:
        pass
    return info


def land_next(
    repo: Path,
    allow_test_edit: bool = False,
    dry_run: bool = False,
    background: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Transactionally verify & land the next queued commit via Trusted-Main scratch worktree."""
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    if background:
        if dry_run:
            raise RuntimeError("`campaign land --bg` cannot be combined with read-only `--dry-run`.")
        log_path = run_dir / "logs" / f"land_bg_{time.time_ns()}_{os.getpid()}.log"
        kit_root = str(Path(__file__).resolve().parent.parent)
        env = strip_lease_env()
        env["PYTHONPATH"] = kit_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [sys.executable, "-m", "kaze_kit.cli", "campaign", "land", "--repo", str(repo)]
        if allow_test_edit:
            cmd.append("--allow-test-edit")
        if run_id:
            cmd += ["--run-id", run_id]
        popen_kwargs: dict[str, Any] = {}
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        with _state_lock(repo):
            st_bg = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            existing_pid = st_bg.get("bg_land_pid")
            if existing_pid is not None and _pid_alive(int(existing_pid)):
                return {"started_background": False, "already_running": True, "pid": int(existing_pid)}
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=lf, stderr=subprocess.STDOUT, **popen_kwargs)
            st_bg["bg_land_pid"] = proc.pid
            st_bg["updated_at"] = utc_now()
            atomic_write_json(run_dir / "state.json", st_bg)
        return {"started_background": True, "pid": proc.pid, "log": str(log_path)}

    # Auto-heal any prior crashed landing before acquiring lock
    _reconcile_unlocked(repo, run_dir)

    try:
        return _land_next_sync(repo, run_dir, allow_test_edit=allow_test_edit, dry_run=dry_run)
    finally:
        if not dry_run:
            try:
                with _state_lock(repo):
                    st_fin = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                    if st_fin.get("bg_land_pid") == os.getpid():
                        st_fin.pop("bg_land_pid", None)
                        st_fin["updated_at"] = utc_now()
                        atomic_write_json(run_dir / "state.json", st_fin)
            except Exception:
                pass


def _land_next_sync(
    repo: Path,
    run_dir: Path,
    allow_test_edit: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    with _land_lock(repo):
        with _state_lock(repo):
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            queued = [q for q in state["queue"] if q.get("status") == "queued"]
            if not queued:
                return {"landed": False, "reason": "queue_empty"}
            item = dict(queued[0])
            lane = item["lane"]
            cand_sha = item["sha"]
            lane_info = dict(state["lanes"][lane])
            other_active_owned = [
                f
                for lname, linfo in state.get("lanes", {}).items()
                if lname != lane and linfo.get("status") == "active"
                for f in linfo.get("owned_files", [])
            ]
            main_sha = state["main_sha"]
            baseline_sha = state["baseline_sha"]
            phase = state.get("phase", "micro_sol")
            consec_nw = int(state.get("consecutive_neutral_warm", 0))
            cum_factor = float(state.get("cumulative_serve_factor", 1.0))

            if not dry_run:
                for q in state["queue"]:
                    if q.get("id") == item["id"]:
                        q["status"] = "landing"
                        q["landing_pid"] = os.getpid()
                        break
                state["updated_at"] = utc_now()
                atomic_write_json(run_dir / "state.json", state)

        lane_repo = Path(lane_info["repo"])
        scratch = run_dir / "land_tmp"
        build_tmp = run_dir / f"build_tmp_{os.getpid()}"
        cand_bundle_tmp: Path | None = None
        t0 = time.monotonic()

        try:
            # Verify primary repo is clean, on expected branch, and hasn't drifted outside campaign
            if _git(repo, "status", "--porcelain").stdout.strip():
                raise RuntimeError("main_working_tree_dirty")
            cur_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            if config.get("branch") and cur_branch != config["branch"]:
                raise RuntimeError(f"main_branch_mismatch:{cur_branch}!={config['branch']}")
            cur_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
            if cur_head != main_sha:
                raise RuntimeError(f"main_head_drifted:{cur_head[:12]}!={main_sha[:12]}")

            if item.get("allow_neutral_warm") and consec_nw >= MAX_CONSECUTIVE_NEUTRAL_WARM:
                raise RuntimeError(f"consecutive_neutral_warm_limit_exceeded:{consec_nw}")

            if scratch.exists():
                _rmtree_force(scratch)
            _git(repo, "clone", "--shared", "--no-checkout", str(repo), str(scratch))
            _git(scratch, "checkout", "-q", main_sha)
            _git(scratch, "fetch", "-q", str(lane_repo), cand_sha)

            # Smart range: if lane rebased onto current `main_sha`, use `main_sha..cand_sha`;
            # otherwise fetch `last_landed_sha` if needed and cherry-pick `last_landed_sha..cand_sha`.
            is_rebased = _git(scratch, "merge-base", "--is-ancestor", main_sha, cand_sha, check=False).returncode == 0
            if is_rebased:
                base_range = f"{main_sha}..{cand_sha}"
            else:
                last_sha = lane_info["last_landed_sha"]
                if _git(scratch, "cat-file", "-e", f"{last_sha}^{{commit}}", check=False).returncode != 0:
                    _git(scratch, "fetch", "-q", str(lane_repo), last_sha, check=False)
                base_range = f"{last_sha}..{cand_sha}"

            cp = _git(scratch, "cherry-pick", "-n", base_range, check=False)
            if cp.returncode != 0:
                raise RuntimeError(f"merge_conflict:{cp.stderr.strip()[:200]}")

            _git(scratch, "add", "-A")
            changed_files = _validate_staged_diff(
                repo,
                scratch,
                owned_files=list(lane_info.get("owned_files", [])),
                phase=phase,
                allow_test_edit=allow_test_edit,
                other_active_owned=other_active_owned,
            )

            # Strictly read-only dry-run: NEVER commit, merge, or mutate state.json / HISTORY.md!
            if dry_run:
                return {
                    "dry_run": True,
                    "landed": False,
                    "would_land": True,
                    "lane": lane,
                    "sha": cand_sha,
                    "range": base_range,
                    "changed_files": changed_files,
                }

            # Commit verified pre-build tree FIRST so build.py/gen.py can NEVER smuggle files into `main`!
            _git(scratch, *_git_identity_args(repo), "commit", "-q", "-m", item["summary"])
            new_sha = _git(scratch, "rev-parse", "HEAD").stdout.strip()

            # Build & verify in a separate ephemeral clone of `new_sha`
            if build_tmp.exists():
                _rmtree_force(build_tmp)
            _git(repo, "clone", "--shared", "--no-checkout", str(scratch), str(build_tmp))
            _git(build_tmp, "checkout", "-q", new_sha)

            det_now = detect_runtime(repo, runtime_override=config["runtime"])
            config["target_key"] = _resolve_target_key(repo, config["runtime"], det_now.model_meta, config["gpu_ids"])
            ref_bundle = run_dir / "bundles" / main_sha[:12]
            ref_manifest, ref_kernels = _build_clean_ref_bundle(repo, run_dir, main_sha, config, ref_bundle)

            cand_bundle_tmp = run_dir / "bundles" / f"cand_{cand_sha[:12]}_{os.getpid()}"
            cand_manifest, cand_kernels = _build_and_gen_bundle(
                build_tmp, repo, config, cand_bundle_tmp, run_static_audit=True
            )
            adapter = get_adapter(build_tmp, runtime_override=config["runtime"])
            weights = [(repo / Path(w).expanduser()).resolve() for w in config.get("weights", [])]
            gpu_spec = format_gpu_spec(config.get("gpu_ids", [0]))
            anchor_dir = Path(config["anchor_dir"])
            _verify_anchor_integrity(anchor_dir, config.get("anchor_hashes", {}))

            # Always execute Trusted-Main's exact `scripts/check.py` (never candidate's copy)
            trusted_check = repo / "scripts" / "check.py"
            g0 = run_g0_static(
                build_tmp,
                adapter,
                cand_manifest,
                cand_kernels,
                check_mode="dev",
                check_script=trusted_check,
                profile=config.get("profile"),
                require_check_script=True,
                gpu=gpu_spec,
            )
            if not g0.passed:
                raise RuntimeError(f"G0:{g0.reason}")

            eff_logits_first = (phase == "macro_lhf") if item.get("logits_first") is None else bool(item["logits_first"])
            g2 = run_g2_fast_correctness(
                repo,
                adapter,
                ref_manifest,
                cand_manifest,
                ref_kernels,
                cand_kernels,
                weights,
                anchor_dir,
                gpu=gpu_spec,
                kl_limit=config.get("kl_limit"),
                logits_first=eff_logits_first,
                skip_span=bool(item.get("skip_span")),
            )
            if not g2.passed:
                raise RuntimeError(f"G2:{g2.reason}")

            g4 = run_g3_g4_abba(
                repo,
                adapter,
                ref_manifest,
                cand_manifest,
                ref_kernels,
                cand_kernels,
                repo / config["serve_workload"],
                (repo / config["guard_workload"]) if config.get("guard_workload") else None,
                weights,
                gpu=gpu_spec,
                screen_first=True,
                allow_neutral_warm=bool(item.get("allow_neutral_warm")),
            )
            if not g4.passed:
                raise RuntimeError(f"G3/G4:{g4.reason}")

            sd = g4.details.get("serve", {}).get("delta_pct")
            gd = g4.details.get("guard", {}).get("delta_pct")
            serve_delta_val = float(sd) if isinstance(sd, (int, float)) else 0.0
            new_cum_factor = cum_factor * (1.0 + serve_delta_val / 100.0)
            cum_pct = (new_cum_factor - 1.0) * 100.0
            if item.get("allow_neutral_warm") and cum_pct < MAX_CUMULATIVE_REGRESS_PCT:
                raise RuntimeError(f"cumulative_regression_vs_baseline:{cum_pct:.2f}%<{MAX_CUMULATIVE_REGRESS_PCT}%")

            serve_delta_str = f"{sd:+.2f}%" if isinstance(sd, (int, float)) else "-"
            guard_delta_str = f"{gd:+.2f}%" if isinstance(gd, (int, float)) else "-"
            verdict_summary = {"g0": g0.to_dict(), "g2": g2.to_dict(), "g4": g4.to_dict()}
            flags_list = []
            if item.get("allow_neutral_warm"):
                flags_list.append("neutral-warm")
            if allow_test_edit:
                flags_list.append("allow-test-edit")
            if item.get("skip_span"):
                flags_list.append("skip-span")
            flags_str = ",".join(flags_list) or "-"

            # Write WAL `pending_land` BEFORE `git merge --ff-only` so crashes mid-merge self-heal completely!
            with _state_lock(repo):
                st_wal = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                st_wal["pending_land"] = {
                    "id": item["id"],
                    "lane": lane,
                    "cand_sha": cand_sha,
                    "new_sha": new_sha,
                    "summary": item["summary"],
                    "allow_neutral_warm": bool(item.get("allow_neutral_warm")),
                    "allow_test_edit": bool(allow_test_edit),
                    "new_cum_factor": round(new_cum_factor, 6),
                    "serve_delta_val": serve_delta_val,
                    "serve_delta_str": serve_delta_str,
                    "guard_delta_str": guard_delta_str,
                    "flags_str": flags_str,
                    "cand_bundle": cand_bundle_tmp.name if cand_bundle_tmp is not None else None,
                    "duration_s": round(time.monotonic() - t0, 2),
                }
                atomic_write_json(run_dir / "state.json", st_wal)

            _git(repo, "fetch", "-q", str(scratch), new_sha)
            _git(repo, "merge", "--ff-only", "-q", "FETCH_HEAD")
            merged_main = True

            if cand_bundle_tmp.is_dir():
                final_bundle = run_dir / "bundles" / new_sha[:12]
                if final_bundle.exists():
                    _rmtree_force(final_bundle)
                os.replace(cand_bundle_tmp, final_bundle)
                _set_pointer(run_dir / "bundles", "current", "CURRENT_BUNDLE", new_sha[:12])
                _prune_old_bundles(run_dir, baseline_sha, new_sha)

            duration_s = time.monotonic() - t0

            # Re-read latest `state.json` under `state.lock` to preserve all concurrent submissions/edits!
            with _state_lock(repo):
                latest = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                for q in latest["queue"]:
                    if q.get("id") == item["id"]:
                        q["status"] = "landed"
                        q["landed_sha"] = new_sha
                        q.pop("landing_pid", None)
                        break
                latest["main_sha"] = new_sha
                latest["pending_land"] = None
                latest["landed_count"] = int(latest.get("landed_count", 0)) + 1
                latest["consecutive_empty_epochs"] = 0
                latest["consecutive_neutral_warm"] = (
                    int(latest.get("consecutive_neutral_warm", 0)) + 1 if item.get("allow_neutral_warm") else 0
                )
                latest["cumulative_serve_factor"] = round(new_cum_factor, 6)
                if lane in latest["lanes"]:
                    latest["lanes"][lane]["last_landed_sha"] = cand_sha

                append_jsonl(
                    run_dir / "events.jsonl",
                    {
                        "ts": utc_now(),
                        "event": "land_pass",
                        "id": item["id"],
                        "lane": lane,
                        "sha": new_sha,
                        "delta_pct": serve_delta_val,
                        "duration_s": round(duration_s, 2),
                        "allow_neutral_warm": bool(item.get("allow_neutral_warm")),
                        "allow_test_edit": bool(allow_test_edit),
                        "summary": item["summary"],
                    },
                )
                latest["median_land_min"] = _recompute_median_land_min(run_dir, float(latest.get("median_land_min", 3.0)))
                latest["updated_at"] = utc_now()

                hist_path = run_dir / "HISTORY.md"
                hist_text = hist_path.read_text(encoding="utf-8", errors="replace") if hist_path.is_file() else ""
                if f"`{new_sha[:10]}`" not in hist_text:
                    with hist_path.open("a", encoding="utf-8") as hfh:
                        hfh.write(
                            f"| {latest['landed_count']} | `{new_sha[:10]}` | `{lane}` | {item['summary']} | "
                            f"{serve_delta_str} | {guard_delta_str} | {duration_s:.1f}s | `{flags_str}` | LANDED |\n"
                        )
                # Clearing `pending_land` in `state.json` is the final commit point after events.jsonl + HISTORY.md.
                atomic_write_json(run_dir / "state.json", latest)
            return {"landed": True, "sha": new_sha, "duration_s": round(duration_s, 2), "verdict": verdict_summary}
        except Exception as exc:
            duration_s = time.monotonic() - t0
            reason = str(exc)
            if locals().get("merged_main"):
                # `git merge --ff-only` ALREADY advanced `main`: NEVER destroy `pending_land` WAL
                # or mark the landed commit rejected — let `_reconcile_unlocked` heal idempotently!
                return {
                    "landed": True,
                    "wal_pending_recovery": True,
                    "post_merge_warning": reason,
                    "duration_s": round(duration_s, 2),
                }
            if not dry_run:
                with _state_lock(repo):
                    latest = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                    for q in latest["queue"]:
                        if q.get("id") == item["id"]:
                            q["status"] = "rejected"
                            q["reject_reason"] = reason
                            q.pop("landing_pid", None)
                            break
                    latest["pending_land"] = None
                    latest["rejected_count"] = int(latest.get("rejected_count", 0)) + 1
                    append_jsonl(
                        run_dir / "events.jsonl",
                        {
                            "ts": utc_now(),
                            "event": "land_reject",
                            "id": item["id"],
                            "lane": lane,
                            "sha": cand_sha,
                            "duration_s": round(duration_s, 2),
                            "allow_test_edit": bool(allow_test_edit),
                            "reason": reason,
                        },
                    )
                    latest["median_land_min"] = _recompute_median_land_min(run_dir, float(latest.get("median_land_min", 3.0)))
                    latest["updated_at"] = utc_now()
                    atomic_write_json(run_dir / "state.json", latest)
                record_attempt(repo, lane, item["summary"], "rejected", reason, commit_sha=cand_sha, run_id=run_dir.name)
            return {"landed": False, "dry_run": dry_run, "reason": reason, "duration_s": round(duration_s, 2)}
        finally:
            cleanup_targets = (scratch, build_tmp) if locals().get("merged_main") else (scratch, build_tmp, cand_bundle_tmp)
            for p in cleanup_targets:
                if p is not None and p.exists():
                    try:
                        _rmtree_force(p)
                    except OSError:
                        pass


def write_handoff(
    repo: Path,
    next_plan: str = "",
    save_wip: bool = True,
    epoch_landed: int | None = None,
    quota_paused: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Deterministically generate `< 2 KB` Epoch `handoff.md`, save staged+unstaged WIP patches, check circuit breaker."""
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)
    with _state_lock(repo):
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        attempts = read_jsonl(run_dir / "attempts.jsonl")
        dead_ends = [a for a in attempts if a.get("outcome") in ("rejected", "no_go", "falsified")]

        wip_files: list[Path] = []
        untracked_files: list[str] = []
        if save_wip:
            wip_dir = run_dir / "wip"
            wip_dir.mkdir(parents=True, exist_ok=True)
            # Capture BOTH staged and unstaged changes via `git diff --binary HEAD`
            main_diff = _git(repo, "diff", "--binary", "HEAD", check=False).stdout
            if main_diff.strip():
                wf = wip_dir / f"epoch_{state['epoch']:03d}_main.patch"
                wf.write_text(main_diff, encoding="utf-8")
                wip_files.append(wf)
            for u in _git(repo, "ls-files", "--others", "--exclude-standard", check=False).stdout.splitlines():
                if u.strip():
                    untracked_files.append(f"main:{u.strip()}")
            for lname, linfo in state.get("lanes", {}).items():
                if linfo.get("status") != "active":
                    continue
                lrepo = Path(linfo.get("repo", ""))
                if lrepo.is_dir():
                    ldiff = _git(lrepo, "diff", "--binary", "HEAD", check=False).stdout
                    if ldiff.strip():
                        wf = wip_dir / f"epoch_{state['epoch']:03d}_{lname}.patch"
                        wf.write_text(ldiff, encoding="utf-8")
                        wip_files.append(wf)
                    for u in _git(lrepo, "ls-files", "--others", "--exclude-standard", check=False).stdout.splitlines():
                        if u.strip():
                            untracked_files.append(f"{lname}:{u.strip()}")

        # Deterministically compute `epoch_landed` when omitted (prevents silent circuit-breaker bypass!)
        eff_epoch_landed = (
            int(epoch_landed)
            if epoch_landed is not None
            else max(0, int(state.get("landed_count", 0)) - int(state.get("epoch_start_landed_count", 0)))
        )

        # Check time budget expiration
        budget_expired = False
        created = _parse_utc(str(config.get("created_at", "")))
        budget_h = float(config.get("budget_hours", 0.0) or 0.0)
        if created is not None and budget_h > 0:
            elapsed_h = (dt.datetime.now(dt.timezone.utc) - created).total_seconds() / 3600.0
            if elapsed_h >= budget_h:
                budget_expired = True

        if quota_paused:
            state["status"] = "paused_quota"
        elif budget_expired:
            state["status"] = "stopped_budget"
        else:
            if eff_epoch_landed == 0:
                state["consecutive_empty_epochs"] = int(state.get("consecutive_empty_epochs", 0)) + 1
            else:
                state["consecutive_empty_epochs"] = 0
            if state["consecutive_empty_epochs"] >= 2:
                state["status"] = "stopped_circuit_breaker"

        gen_map: list[str] = []
        gen_dir = repo / "scripts" / "gen"
        if gen_dir.is_dir():
            for pyf in sorted(gen_dir.glob("*.py")):
                line_cnt = len(pyf.read_text(encoding="utf-8", errors="replace").splitlines())
                gen_map.append(f"`scripts/gen/{pyf.name}` ({line_cnt}L)")

        wip_label = ", ".join(f"`{w.relative_to(repo).as_posix()}`" for w in wip_files) if wip_files else "`none`"
        untracked_label = ", ".join(f"`{u}`" for u in untracked_files[:15]) if untracked_files else "`none`"
        lines = [
            f"# Epoch {state['epoch']} Handoff (`{state['run_id']}`)",
            "",
            f"- **Updated**: `{utc_now()}`",
            f"- **Status**: `{state['status']}` · **Phase**: `{state['phase']}`",
            f"- **Main SHA**: `{state['main_sha'][:12]}` (Landed: `{state['landed_count']}` [this epoch: `{eff_epoch_landed}`], Rejected: `{state['rejected_count']}`, Median Land: `{state['median_land_min']}m`)",
            f"- **Consecutive Empty Epochs**: `{state['consecutive_empty_epochs']}` / `2` (circuit breaker)",
            f"- **WIP Patches**: {wip_label}",
            f"- **Untracked WIP Files**: {untracked_label}",
        ]
        if gen_map:
            lines.append(f"- **Scoped Gen Modules**: {', '.join(gen_map)}")

        lines += ["", "## Dead-Ends Ledger (DO NOT RE-TRY)", ""]
        if dead_ends:
            for d in dead_ends[-15:]:
                lines.append(f"- `{d.get('op')}`: {d.get('hypothesis')} -> `{d.get('outcome')}` (`{d.get('reason')}`)")
        else:
            lines.append("- *(none recorded yet)*")

        lines += [
            "",
            "## Next Epoch Action",
            "",
            next_plan.strip() or "Run `kaze-kit campaign status` and `kaze-kit roofline` to pick the highest recoverable op.",
            "",
        ]

        handoff_path = run_dir / "handoff.md"
        handoff_path.write_text("\n".join(lines), encoding="utf-8")

        state["epoch"] = int(state["epoch"]) + 1
        state["epoch_start_landed_count"] = int(state.get("landed_count", 0))
        state["updated_at"] = utc_now()
        atomic_write_json(run_dir / "state.json", state)
        append_jsonl(
            run_dir / "events.jsonl",
            {
                "ts": utc_now(),
                "event": "handoff",
                "next_epoch": state["epoch"],
                "epoch_landed": eff_epoch_landed,
                "status": state["status"],
                "wip": [str(w) for w in wip_files],
            },
        )
        return {
            "handoff": str(handoff_path),
            "wip_patches": [str(w) for w in wip_files],
            "untracked_files": untracked_files,
            "epoch_landed": eff_epoch_landed,
            "status": state["status"],
            "next_epoch": state["epoch"],
            "should_continue_ralph": state["status"] == "running",
        }


def campaign_status(repo: Path, reconcile: bool = True, run_id: str | None = None) -> dict[str, Any]:
    repo = resolve_main_repo(repo)
    run_dir = resolve_run_dir(repo, run_id)

    rec = _reconcile_unlocked(repo, run_dir) if reconcile else {
        "cleaned_abandoned_scratch": False,
        "healed_pending_land": False,
        "reset_stale_landing": 0,
    }

    with _state_lock(repo):
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))

        # Check time budget expiration
        created = _parse_utc(str(config.get("created_at", "")))
        budget_h = float(config.get("budget_hours", 0.0) or 0.0)
        if state["status"] == "running" and created is not None and budget_h > 0:
            elapsed_h = (dt.datetime.now(dt.timezone.utc) - created).total_seconds() / 3600.0
            if elapsed_h >= budget_h:
                state["status"] = "stopped_budget"
                state["updated_at"] = utc_now()
                atomic_write_json(run_dir / "state.json", state)

    head_sha = _git(repo, "rev-parse", "HEAD", check=False).stdout.strip()
    main_drifted = bool(head_sha and head_sha != state.get("main_sha"))
    queued = [q for q in state.get("queue", []) if q.get("status") == "queued"]
    landing_live = [
        q for q in state.get("queue", [])
        if q.get("status") == "landing" and _pid_alive(int(q.get("landing_pid") or 0))
    ]
    bg_pid_live = _pid_alive(int(state.get("bg_land_pid") or 0))
    active_lanes = [k for k, v in state.get("lanes", {}).items() if v.get("status") == "active"]

    if state["status"] in ("converged", "stopped", "stopped_circuit_breaker", "stopped_budget"):
        next_action = "STOP_SIGN_OFF"
    elif state["status"] == "paused_quota":
        next_action = "PAUSED_QUOTA_RUN_RESUME"
    elif main_drifted:
        next_action = "MAIN_HEAD_DRIFTED_RESOLVE"
    elif landing_live or bg_pid_live:
        next_action = "AWAIT_BG_LAND"
    elif queued:
        next_action = "LAND_QUEUE"
    elif not state.get("macro_lhf_audited"):
        next_action = "RUN_MACRO_LHF_AUDIT"
    elif active_lanes:
        next_action = "AWAIT_OR_LAND_LANES"
    else:
        next_action = "ROOFLINE_AND_DISPATCH"

    return {
        "run_dir": str(run_dir),
        "cleaned_abandoned_scratch": rec["cleaned_abandoned_scratch"],
        "healed_pending_land": rec["healed_pending_land"],
        "main_drifted": main_drifted,
        "next_action": next_action,
        "should_continue_ralph": state["status"] == "running",
        "queued_count": len(queued),
        "landing_count": len(landing_live),
        "active_lanes": active_lanes,
        "config": config,
        "state": state,
    }


# --- Isolated `kaze-explore` (parallel `explore/<topic>` tracks -> `integrate/<combo>`) ---


def _init_isolated_branch_workspace(
    repo: Path,
    kind: str,
    name: str,
    base_ref: str = "HEAD",
    master_baseline_kl: float = 0.0,
) -> dict[str, Any]:
    if not SLUG_RE.match(name):
        raise ValueError(f"Invalid {kind} name `{name}`: must match {SLUG_RE.pattern}")
    repo = resolve_main_repo(repo)
    branch = f"{kind}/{name}"
    ws_dir = repo / KAZE_DIR / kind / name
    wt_dir = ws_dir / "worktree"
    ws_dir.mkdir(parents=True, exist_ok=True)
    ensure_lockfiles(repo, [0], host_bench=True)

    # Prune stale git worktree registrations so recreating a deleted dir succeeds cleanly
    _git(repo, "worktree", "prune", check=False)

    base_sha = _git(repo, "rev-parse", "--verify", f"{base_ref}^{{commit}}").stdout.strip()
    if wt_dir.exists():
        raise RuntimeError(f"Worktree already exists: {wt_dir}")

    exists = _git(repo, "show-ref", "--verify", f"refs/heads/{branch}", check=False).returncode == 0
    if exists:
        branch_sha = _git(repo, "rev-parse", f"refs/heads/{branch}").stdout.strip()
        if base_ref != "HEAD" and _git(repo, "merge-base", "--is-ancestor", base_sha, branch_sha, check=False).returncode != 0:
            raise RuntimeError(
                f"Branch `{branch}` already exists at {branch_sha[:12]} (diverged from requested --base {base_sha[:12]})."
            )
        _git(repo, "worktree", "add", "-q", str(wt_dir), branch)
    else:
        _git(repo, "worktree", "add", "-q", "-b", branch, str(wt_dir), base_sha)

    state = {
        "kind": kind,
        "name": name,
        "branch": branch,
        "base_sha": base_sha,
        "master_baseline_kl": master_baseline_kl,
        "anchor_dir": str(repo / KAZE_DIR / ANCHOR_SUBDIR),
        "worktree": str(wt_dir),
        "phase": "phase1_falsify" if kind == "explore" else "replay_and_couple",
        "created_at": utc_now(),
    }
    atomic_write_json(ws_dir / "state.json", state)
    append_jsonl(ws_dir / "events.jsonl", {"ts": utc_now(), "event": f"{kind}_init", **state})
    return state


def init_explore_track(repo: Path, topic: str, base_ref: str = "HEAD", master_baseline_kl: float = 0.0) -> dict[str, Any]:
    """Create isolated `explore/<topic>` worktree under `.kaze/explore/<topic>/worktree/`."""
    return _init_isolated_branch_workspace(repo, "explore", topic, base_ref=base_ref, master_baseline_kl=master_baseline_kl)


def init_integrate_combo(repo: Path, combo: str, base_ref: str = "HEAD", master_baseline_kl: float = 0.0) -> dict[str, Any]:
    """Create isolated `integrate/<combo>` worktree under `.kaze/integrate/<combo>/worktree/`."""
    return _init_isolated_branch_workspace(repo, "integrate", combo, base_ref=base_ref, master_baseline_kl=master_baseline_kl)


def record_explore_attempt(
    repo: Path,
    topic: str,
    hypothesis: str,
    outcome: str,
    reason: str,
    kind: str = "explore",
    delta_pct: float | None = None,
    kl_value: float | None = None,
) -> dict[str, Any]:
    """Append a structured falsification/Pareto attempt to `.kaze/{explore,integrate}/<name>/attempts.jsonl`."""
    if kind not in ("explore", "integrate"):
        raise ValueError("kind must be 'explore' or 'integrate'")
    repo = resolve_main_repo(repo)
    ws_dir = repo / KAZE_DIR / kind / topic
    ws_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": utc_now(),
        "kind": kind,
        "topic": topic,
        "hypothesis": hypothesis,
        "outcome": outcome,
        "reason": reason,
        "delta_pct": delta_pct,
        "kl_value": kl_value,
    }
    append_jsonl(ws_dir / "attempts.jsonl", entry)
    return entry
