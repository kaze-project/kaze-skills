"""Sandbox-safe exclusive GPU & host-bench leases via canonical flock(2) / msvcrt.

All four Kaze skills share ONE lock directory per primary repo (`.kaze/locks/`) paired with
host-wide `/tmp/kaze-gpu<id>.lock` (canonical `/tmp` on POSIX, independent of `TMPDIR`) in
sorted lock order so concurrent repos or worktrees never deadlock or split-brain.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator

from . import KAZE_DIR, LOCK_SUBDIR

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

GPU_LEASE_ENV = "KAZE_KIT_GPU_LEASE"
HOST_BENCH_LEASE_ENV = "KAZE_KIT_HOST_BENCH_LEASE"
PARENT_LEASE_ENV = "KAZE_KIT_PARENT_LEASE"
EXIT_BUSY = 75
_WAIT_IDLE_POLL_S = 2.0

_GPU_SELECTOR_RE = re.compile(r"[0-9]+|(?:GPU|MIG)-[A-Za-z0-9/-]+")
_GPU_LOCK_RE = re.compile(r"^(kaze-)?gpu([0-9]+|(?:GPU|MIG)-[A-Za-z0-9_-]+)\.lock$")
_LEASE_ID_RE = re.compile(r"^[0-9a-f]{16}$")

# Process-local thread-owned re-entrancy table (`key -> (owner_tid, count)`).
# `count == 0` marks an in-flight OS flock acquisition reservation by `owner_tid`.
_LOCK_TABLE_GUARD = threading.Lock()
_LOCK_TABLE_COND = threading.Condition(_LOCK_TABLE_GUARD)
_HELD_LOCKS: dict[str, tuple[int, int]] = {}


def strip_lease_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` stripped of any inherited lease env vars for child processes."""
    out = dict(os.environ if env is None else env)
    out.pop(GPU_LEASE_ENV, None)
    out.pop(HOST_BENCH_LEASE_ENV, None)
    out.pop(PARENT_LEASE_ENV, None)
    return out


class GpuSelectionError(ValueError):
    """The requested CUDA ordinals cannot be mapped to visible devices."""


def parse_gpu_ids(spec: str | int | list[int]) -> list[int]:
    """Preserve logical-to-visible device order. Only lock acquisition sorts."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",")]
        if not all(re.fullmatch(r"\+?[0-9]+", p) for p in parts):
            raise GpuSelectionError(f"Invalid GPU specification: {spec!r}")
        ids = [int(p) for p in parts]
    else:
        ids = list(spec) if isinstance(spec, list) else [spec]
    if not ids or any(type(v) is not int or not 0 <= v < 2**32 for v in ids):
        raise GpuSelectionError(f"Invalid GPU ordinal list: {spec!r}")
    if len(set(ids)) != len(ids):
        raise GpuSelectionError(f"Duplicate GPU ordinal in {spec!r}")
    return ids


def visible_gpu_selectors(gpu_ids: list[int]) -> list[str]:
    """Map ordered runtime ordinals through an inherited CUDA visibility mask."""
    if not gpu_ids:
        return []
    gpu_ids = parse_gpu_ids(gpu_ids)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return [str(g) for g in gpu_ids]
    visible: list[str] = []
    for item in mask.split(","):
        selector = item.strip()
        if not _GPU_SELECTOR_RE.fullmatch(selector):
            break
        if selector.isdecimal():
            selector = str(int(selector))
        if selector in visible:
            raise GpuSelectionError(f"Duplicate device in CUDA_VISIBLE_DEVICES={mask!r}")
        visible.append(selector)
    if max(gpu_ids) >= len(visible):
        raise GpuSelectionError(f"GPU selection {gpu_ids} outside CUDA_VISIBLE_DEVICES={mask!r}")
    return [visible[g] for g in gpu_ids]


def format_gpu_spec(gpu: str | int | list[int]) -> str:
    return ",".join(str(g) for g in parse_gpu_ids(gpu))


def resolve_main_repo(repo: Path) -> Path:
    """Resolve primary repo root safely from secondary worktrees, nested dirs, or multi-hop shared clones."""
    cur = repo.resolve()
    seen: set[Path] = set()
    while cur not in seen:
        seen.add(cur)
        # 1. Shared clone alternates (`.git/objects/info/alternates`) point at parent `.git/objects`
        alt_file = cur / ".git" / "objects" / "info" / "alternates"
        if alt_file.is_file():
            jumped = False
            for line in alt_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    alt = Path(line)
                    if not alt.is_absolute():
                        alt = (alt_file.parent / alt).resolve()
                    else:
                        alt = alt.resolve()
                    if alt.name == "objects" and alt.parent.name == ".git":
                        cur = alt.parent.parent.resolve()
                        jumped = True
                        break
            if jumped:
                continue

        # 2. Secondary worktree `.git` file pointing at `<main>/.git/worktrees/<name>`
        marker = cur / ".git"
        if marker.is_file():
            text = marker.read_text(encoding="utf-8", errors="replace").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (cur / gitdir).resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    common = Path(commondir_file.read_text(encoding="utf-8", errors="replace").strip())
                    if not common.is_absolute():
                        common = (gitdir / common).resolve()
                    if common.name == ".git":
                        cur = common.parent.resolve()
                        continue

        # 3. Fallback to `git rev-parse --git-common-dir` for subdirectories inside a repo/worktree/shared clone
        if not marker.exists():
            try:
                proc = subprocess.run(
                    ["git", "rev-parse", "--git-common-dir"],
                    cwd=str(cur),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=5,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    common = Path(proc.stdout.strip())
                    if not common.is_absolute():
                        common = (cur / common).resolve()
                    else:
                        common = common.resolve()
                    if common.name == ".git":
                        cur = common.parent.resolve()
                        continue
            except Exception:
                pass
        break
    return cur


def _host_lock_dir() -> Path:
    if os.name == "posix" and Path("/tmp").is_dir():
        return Path("/tmp")
    return Path(tempfile.gettempdir())


def _touch_lockfile(path: Path) -> None:
    if path.is_symlink():
        raise RuntimeError(f"Refusing symlink lockfile: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags, 0o644)
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\n")
            finally:
                os.close(fd)
        except OSError:
            pass


def _lock_sort_key(path: Path) -> tuple[int, int, int, str]:
    """Global host-wide canonical lock order: GPU locks (host then repo, by ordinal) < host_bench < other."""
    name = path.name
    match = _GPU_LOCK_RE.fullmatch(name)
    if match:
        selector = match.group(2)
        host = match.group(1) and path.parent == _host_lock_dir()
        ordinal = int(selector) if selector.isdecimal() else 2**32
        return (0, ordinal, 0 if host else 1, str(path))
    if name == "host_bench.lock":
        return (1, 0, 0, str(path))
    return (2, 0, 0, str(path))


def ensure_lockfiles(repo: Path, gpu_ids: list[int], host_bench: bool = True) -> list[Path]:
    """Pre-create canonical lock inodes once so sandboxed POSIX workers can open O_RDONLY."""
    main_repo = resolve_main_repo(repo)
    lock_dir = main_repo / KAZE_DIR / LOCK_SUBDIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = _host_lock_dir()
    paths: list[Path] = []
    for selector in set(visible_gpu_selectors(gpu_ids)):
        gid = selector.replace("/", "_")
        for p in (tmp_dir / f"kaze-gpu{gid}.lock", lock_dir / f"gpu{gid}.lock"):
            _touch_lockfile(p)
            paths.append(p)
    if host_bench:
        hb = lock_dir / "host_bench.lock"
        _touch_lockfile(hb)
        paths.append(hb)
    return sorted(set(paths), key=_lock_sort_key)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except OSError as exc:
        if exc.errno != errno.EPERM:
            return False
    # Guard against un-reaped zombie (`Z`) processes on Linux whose PID still responds to `kill(pid, 0)`.
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.is_file():
        try:
            raw = stat_p.read_text(encoding="utf-8", errors="replace")
            rp = raw.rfind(")")
            if rp != -1:
                fields = raw[rp + 1 :].split()
                if fields and fields[0] in ("Z", "X", "x"):
                    return False
        except OSError:
            pass
    return True


def _acquire_one(path: Path, timeout_s: float | None) -> int:
    _touch_lockfile(path)
    deadline = None if timeout_s is None else (time.monotonic() + max(0.0, timeout_s))

    if fcntl is not None:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        while True:
            fd = os.open(str(path), flags)
            try:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError(f"Lock busy: {path}")
                        time.sleep(0.05)
                # Verify locked fd still matches current directory entry inode (no unlink race)
                st_fd = os.fstat(fd)
                try:
                    st_path = os.lstat(path)
                except OSError:
                    st_path = None
                if st_path is not None and st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
                    return fd
                # Inode replaced under our feet; release and retry
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                _touch_lockfile(path)
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise

    if msvcrt is not None:
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\n")
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return fd
                except OSError:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(f"Lock busy: {path}")
                    time.sleep(0.05)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    return os.open(str(path), os.O_RDONLY)


def _release_one(fd: int) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _is_ancestor_pid(target_pid: int) -> bool:
    """Verify `target_pid` is the immediate parent or an ancestor via Linux `/proc/<pid>/stat`."""
    if target_pid <= 0 or target_pid == os.getpid():
        return False
    ppid = os.getppid()
    if ppid == target_pid:
        return True
    cur = ppid
    seen: set[int] = {os.getpid()}
    for _ in range(64):
        if cur <= 1 or cur in seen:
            return False
        seen.add(cur)
        stat_p = Path(f"/proc/{cur}/stat")
        if not stat_p.is_file():
            return False
        try:
            raw = stat_p.read_text(encoding="utf-8", errors="replace")
            rp = raw.rfind(")")
            if rp == -1:
                return False
            fields = raw[rp + 1 :].split()
            if len(fields) < 2 or not fields[1].isdigit():
                return False
            nxt = int(fields[1])
        except OSError:
            return False
        if nxt == target_pid:
            return True
        cur = nxt
    return False


def _verified_parent_lease_locks(main_repo: Path) -> set[str]:
    """Return lock paths verifiably held by a live ancestor process via `KAZE_KIT_PARENT_LEASE` + 0o600 nonce file."""
    raw = os.environ.get(PARENT_LEASE_ENV, "").strip()
    if not raw:
        return set()
    try:
        env_data = json.loads(raw)
    except json.JSONDecodeError:
        return set()
    if not isinstance(env_data, dict):
        return set()
    parent_pid = env_data.get("pid")
    nonce = env_data.get("nonce")
    env_locks = env_data.get("locks")
    lease_id = env_data.get("id")
    if (
        isinstance(parent_pid, bool)
        or not isinstance(parent_pid, int)
        or parent_pid <= 0
        or parent_pid == os.getpid()
        or not isinstance(nonce, str)
        or not nonce
        or not isinstance(env_locks, list)
    ):
        return set()
    if lease_id is not None and (not isinstance(lease_id, str) or not _LEASE_ID_RE.match(lease_id)):
        return set()

    if not _is_ancestor_pid(parent_pid) or not _pid_alive(parent_pid):
        return set()

    lock_dir = main_repo / KAZE_DIR / LOCK_SUBDIR
    fname = f".lease_{parent_pid}.json" if lease_id is None else f".lease_{parent_pid}_{lease_id}.json"
    token_path = lock_dir / fname
    try:
        st = os.lstat(token_path)
    except OSError:
        return set()
    if not stat.S_ISREG(st.st_mode):
        return set()
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return set()

    try:
        file_data = json.loads(token_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(file_data, dict):
        return set()
    file_nonce = file_data.get("nonce")
    file_locks = file_data.get("locks")
    if (
        file_data.get("pid") != parent_pid
        or not isinstance(file_nonce, str)
        or not hmac.compare_digest(file_nonce, nonce)
        or not isinstance(file_locks, list)
    ):
        return set()
    fset = {str(p) for p in file_locks if isinstance(p, str)}
    eset = {str(p) for p in env_locks if isinstance(p, str)}
    return fset & eset


@contextmanager
def _publish_parent_lease(repo: Path, held_paths: list[Path]) -> Iterator[str | None]:
    """Write a private `0o600` nonce token file under `.kaze/locks/` so verified child processes avoid self-deadlock."""
    main_repo = resolve_main_repo(repo)
    lock_dir = main_repo / KAZE_DIR / LOCK_SUBDIR
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            yield None
            return
        raise
    pid = os.getpid()
    nonce = secrets.token_hex(32)
    all_locks = sorted({str(p) for p in held_paths} | _verified_parent_lease_locks(main_repo))

    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    token_path: Path | None = None
    lease_id: str | None = None
    fd = -1
    for attempt in range(8):
        if attempt == 0:
            cand_id = None
            cand_path = lock_dir / f".lease_{pid}.json"
        else:
            cand_id = secrets.token_hex(8)
            cand_path = lock_dir / f".lease_{pid}_{cand_id}.json"
        try:
            fd = os.open(str(cand_path), flags, 0o600)
            token_path = cand_path
            lease_id = cand_id
            break
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
                yield None
                return
            raise
    if token_path is None or fd < 0:
        raise RuntimeError(f"Failed to create private lease token file under {lock_dir}")

    payload: dict[str, Any] = {"pid": pid, "nonce": nonce, "locks": all_locks}
    if lease_id is not None:
        payload["id"] = lease_id
    serialized = json.dumps(payload, separators=(",", ":"))
    try:
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        yield serialized
    finally:
        try:
            token_path.unlink()
        except OSError:
            pass


def peek_locks(repo: Path, gpu_ids: list[int], host_bench: bool = False) -> dict[str, Any]:
    """Non-blocking check reporting whether requested GPU/host locks are free."""
    paths = ensure_lockfiles(repo, gpu_ids, host_bench=host_bench)
    busy: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        with _LOCK_TABLE_GUARD:
            if str(p) in _HELD_LOCKS:
                busy.append(str(p))
                continue
        try:
            fd = _acquire_one(p, timeout_s=0.0)
            _release_one(fd)
        except TimeoutError:
            busy.append(str(p))
    return {
        "free": len(busy) == 0,
        "busy": busy,
        "checked": [str(p) for p in paths],
    }


@contextmanager
def acquire_lease(
    repo: Path,
    gpu_ids: list[int],
    host_bench: bool = False,
    wait_timeout: float | None = None,
) -> Iterator[list[Path]]:
    """Acquire canonical sorted GPU (+ optional host_bench) locks with thread-safe re-entrancy & verified parent lease."""
    main_repo = resolve_main_repo(repo)
    paths = ensure_lockfiles(main_repo, gpu_ids, host_bench=host_bench)
    parent_covered = _verified_parent_lease_locks(main_repo)
    tid = threading.get_ident()
    deadline = None if wait_timeout is None else (time.monotonic() + max(0.0, wait_timeout))

    with _LOCK_TABLE_COND:
        thread_held = {k for k, (owner, cnt) in _HELD_LOCKS.items() if owner == tid and cnt > 0}
        effective_held = thread_held | parent_covered
        to_acquire = [p for p in paths if str(p) not in effective_held]
        if to_acquire and effective_held:
            # Forbid out-of-order nested lock upgrade (prevents AB-BA deadlock).
            max_held_key = max(_lock_sort_key(Path(k)) for k in effective_held)
            for p in to_acquire:
                if _lock_sort_key(p) < max_held_key:
                    raise RuntimeError(
                        f"Lock order inversion: cannot acquire `{p}` while holding higher-ordered lock `{max_held_key[3]}`."
                    )

    acquired_fds: list[tuple[str, int | None]] = []
    reentered_keys: list[str] = []
    try:
        for p in paths:
            key = str(p)
            covered_by_parent = key in parent_covered

            reentered = False
            with _LOCK_TABLE_COND:
                while key in _HELD_LOCKS:
                    owner, cnt = _HELD_LOCKS[key]
                    if owner == tid and cnt > 0:
                        _HELD_LOCKS[key] = (tid, cnt + 1)
                        reentered_keys.append(key)
                        reentered = True
                        break
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError(f"Lock busy: {p}")
                        _LOCK_TABLE_COND.wait(timeout=min(0.05, rem))
                    else:
                        _LOCK_TABLE_COND.wait(timeout=0.05)
                if reentered:
                    continue
                if covered_by_parent:
                    # Parent process already holds OS flock; still serialize sibling threads in this process.
                    _HELD_LOCKS[key] = (tid, 1)
                    acquired_fds.append((key, None))
                    continue
                # Reserve `key` for this thread before releasing condition lock for OS flock.
                _HELD_LOCKS[key] = (tid, 0)

            rem_timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                fd = _acquire_one(p, rem_timeout)
            except BaseException:
                with _LOCK_TABLE_COND:
                    if _HELD_LOCKS.get(key) == (tid, 0):
                        _HELD_LOCKS.pop(key, None)
                        _LOCK_TABLE_COND.notify_all()
                raise

            with _LOCK_TABLE_COND:
                _HELD_LOCKS[key] = (tid, 1)
            acquired_fds.append((key, fd))
        yield paths
    finally:
        with _LOCK_TABLE_COND:
            for key in reversed(reentered_keys):
                entry = _HELD_LOCKS.get(key)
                if entry is not None and entry[0] == tid:
                    new_cnt = entry[1] - 1
                    if new_cnt <= 0:
                        _HELD_LOCKS.pop(key, None)
                    else:
                        _HELD_LOCKS[key] = (tid, new_cnt)
            for key, fd in reversed(acquired_fds):
                if fd is not None:
                    _release_one(fd)
                entry = _HELD_LOCKS.get(key)
                if entry is not None and entry[0] == tid:
                    new_cnt = entry[1] - 1
                    if new_cnt <= 0:
                        _HELD_LOCKS.pop(key, None)
                    else:
                        _HELD_LOCKS[key] = (tid, new_cnt)
            _LOCK_TABLE_COND.notify_all()


def query_gpu_processes(gpu_ids: list[int]) -> dict[str, Any]:
    """Fail-closed query of external compute processes scoped strictly to `gpu_ids`."""
    cmd = ["nvidia-smi"]
    if gpu_ids:
        cmd += ["-i", ",".join(visible_gpu_selectors(gpu_ids))]
    cmd += [
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=10,
        )
    except FileNotFoundError:
        return {"ok": False, "error": "nvidia-smi not found", "processes": []}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "processes": []}

    if proc.returncode != 0:
        combined = f"{proc.stdout}\n{proc.stderr}"
        if "Not Supported" in combined or "[N/A]" in combined:
            return {"ok": True, "gpu_ids": gpu_ids, "uma_unsupported": True, "processes": []}
        return {"ok": False, "error": proc.stderr.strip() or f"rc={proc.returncode}", "processes": []}

    out = proc.stdout.strip()
    if not out:
        return {"ok": True, "gpu_ids": gpu_ids, "processes": []}

    procs: list[dict[str, str | None]] = []
    unparsed: list[str] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in ("[Not Supported]", "Not Supported", "[N/A]", "N/A"):
            continue
        # Parse from both ends so commas inside `process_name` never shift `used_memory`.
        head = line.split(",", 2)
        if len(head) == 3 and head[1].strip().isdigit():
            gpu_uuid = head[0].strip()
            pid_s = head[1].strip()
            rest = head[2]
            if "," in rest:
                name_s, used_raw = rest.rsplit(",", 1)
                name_s = name_s.strip()
                used_raw = used_raw.strip()
            else:
                name_s = rest.strip()
                used_raw = ""
            used_upper = used_raw.upper()
            used_mib: str | None = (
                None
                if (not used_raw or used_raw.startswith("[") or used_upper in ("N/A", "NOT SUPPORTED"))
                else used_raw
            )
            procs.append({"gpu_uuid": gpu_uuid, "pid": pid_s, "name": name_s, "used_mib": used_mib})
        else:
            unparsed.append(line)
    if not procs and not unparsed and ("Not Supported" in out or "[N/A]" in out or out.upper() == "N/A"):
        return {"ok": True, "gpu_ids": gpu_ids, "uma_unsupported": True, "processes": []}
    if unparsed:
        return {
            "ok": False,
            "gpu_ids": gpu_ids,
            "error": f"unparseable_nvidia_smi_output:{unparsed[0][:120]}",
            "processes": procs,
        }
    return {"ok": True, "gpu_ids": gpu_ids, "processes": procs}


def _kill_proc_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_with_lease(
    repo: Path,
    cmd: list[str],
    gpu_ids: list[int],
    host_bench: bool = False,
    wait_timeout: float | None = None,
    cmd_timeout: float | None = None,
    wait_idle: bool = False,
) -> int:
    """Execute a command inside its own process group under canonical GPU/host locks."""
    if not cmd:
        raise ValueError("No command provided to run_with_lease")
    try:
        with acquire_lease(repo, gpu_ids, host_bench=host_bench, wait_timeout=wait_timeout) as held_paths:
            if wait_idle:
                idle_deadline = None if wait_timeout is None else (time.monotonic() + max(0.0, wait_timeout))
                while True:
                    info = query_gpu_processes(gpu_ids)
                    if not info.get("ok"):
                        if idle_deadline is None or time.monotonic() >= idle_deadline:
                            sys.stderr.write(
                                f"[kaze-kit lock] wait_idle fail-closed (nvidia-smi error): {info.get('error')}\n"
                            )
                            return EXIT_BUSY
                        time.sleep(min(_WAIT_IDLE_POLL_S, max(0.05, idle_deadline - time.monotonic())))
                        continue
                    if not info.get("processes"):
                        break
                    if idle_deadline is not None and time.monotonic() >= idle_deadline:
                        sys.stderr.write(
                            f"[kaze-kit lock] external GPU processes active: {json.dumps(info['processes'])}\n"
                        )
                        return EXIT_BUSY
                    sleep_s = (
                        _WAIT_IDLE_POLL_S
                        if idle_deadline is None
                        else min(_WAIT_IDLE_POLL_S, max(0.05, idle_deadline - time.monotonic()))
                    )
                    time.sleep(sleep_s)

            with _publish_parent_lease(repo, held_paths) as parent_lease_val:
                child_env = strip_lease_env()
                if parent_lease_val is not None:
                    child_env[PARENT_LEASE_ENV] = parent_lease_val
                popen_kwargs: dict[str, Any] = {"env": child_env}
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, cwd=str(repo), **popen_kwargs)

                interrupted: list[int] = []
                prev_handlers: dict[int, Any] = {}
                if threading.current_thread() is threading.main_thread():
                    def _on_sig(signum: int, _frame: Any) -> None:
                        interrupted.append(signum)
                        _kill_proc_tree(proc)

                    for sig_name in ("SIGTERM", "SIGINT"):
                        sig_obj = getattr(signal, sig_name, None)
                        if sig_obj is not None:
                            try:
                                prev_handlers[int(sig_obj)] = signal.signal(sig_obj, _on_sig)
                            except (ValueError, OSError):
                                pass

                try:
                    rc = proc.wait(timeout=cmd_timeout)
                    if interrupted:
                        return 128 + interrupted[0]
                    return rc
                except subprocess.TimeoutExpired:
                    _kill_proc_tree(proc)
                    sys.stderr.write(f"[kaze-kit lock] command timed out after {cmd_timeout}s\n")
                    return 124
                finally:
                    _kill_proc_tree(proc)
                    for sig_num, old_h in prev_handlers.items():
                        try:
                            signal.signal(sig_num, old_h)
                        except (ValueError, OSError):
                            pass
    except TimeoutError as exc:
        sys.stderr.write(f"[kaze-kit lock] {exc}\n")
        return EXIT_BUSY


def parse_buddyinfo_2mib_mib(text: str, page_size_bytes: int = 4096) -> dict[str, Any]:
    """Parse Linux `/proc/buddyinfo` to estimate contiguous >= 2 MiB physical memory."""
    if page_size_bytes <= 0:
        page_size_bytes = 4096
    target_order = 0
    while (page_size_bytes << target_order) < (2 * 1024 * 1024):
        target_order += 1
    block_mib = max(1, (page_size_bytes << target_order) // (1024 * 1024))

    total_blocks = 0
    zones: list[dict[str, Any]] = []
    per_node_mib: dict[int, int] = {}
    line_re = re.compile(r"Node\s+(\d+),\s+zone\s+(\S+)\s+(.*)")
    for line in text.splitlines():
        m = line_re.search(line)
        if not m:
            continue
        node_id = int(m.group(1))
        counts = [int(x) for x in m.group(3).split() if x.isdigit()]
        zone_blocks = 0
        for order, cnt in enumerate(counts):
            if order >= target_order:
                zone_blocks += cnt * (1 << (order - target_order))
        zone_mib = zone_blocks * block_mib
        total_blocks += zone_blocks
        per_node_mib[node_id] = per_node_mib.get(node_id, 0) + zone_mib
        zones.append(
            {"node": node_id, "zone": m.group(2), "contiguous_2mib_mib": zone_mib}
        )
    return {
        "page_size_bytes": page_size_bytes,
        "target_order": target_order,
        "block_mib": block_mib,
        "contiguous_2mib_mib": total_blocks * block_mib,
        "per_node_2mib_mib": {str(k): v for k, v in sorted(per_node_mib.items())},
        "zones": zones,
    }
