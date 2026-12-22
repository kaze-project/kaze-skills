"""Sandbox-safe exclusive GPU & host-bench leases via canonical flock(2) / msvcrt.

All four Kaze skills share ONE lock directory per primary repo (`.kaze/locks/`) paired with
host-wide `/tmp/kaze-gpu<id>.lock` (canonical `/tmp` on POSIX, independent of `TMPDIR`) in
sorted lock order so concurrent repos or worktrees never deadlock or split-brain.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import signal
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
EXIT_BUSY = 75

# Process-local thread-safe re-entrancy table (never trusted from child environment variables).
_LOCK_TABLE_GUARD = threading.Lock()
_HELD_LOCKS: dict[str, int] = {}


def strip_lease_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` stripped of any inherited lease env vars for child processes."""
    out = dict(os.environ if env is None else env)
    out.pop(GPU_LEASE_ENV, None)
    out.pop(HOST_BENCH_LEASE_ENV, None)
    return out


def parse_gpu_ids(spec: str | int | list[int]) -> list[int]:
    if isinstance(spec, bool):
        raise ValueError("GPU specification must not be boolean")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"GPU ordinal must be >= 0, got {spec}")
        return [spec]
    if isinstance(spec, list):
        ids = [int(x) for x in spec]
        if not ids or any(v < 0 for v in ids):
            raise ValueError(f"Invalid GPU ordinal list: {spec}")
        return sorted(set(ids))
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty GPU specification")
    ids = []
    for p in parts:
        val = int(p)
        if val < 0:
            raise ValueError(f"GPU ordinal must be >= 0, got {val}")
        ids.append(val)
    return sorted(set(ids))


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


def ensure_lockfiles(repo: Path, gpu_ids: list[int], host_bench: bool = True) -> list[Path]:
    """Pre-create canonical lock inodes once so sandboxed POSIX workers can open O_RDONLY."""
    main_repo = resolve_main_repo(repo)
    lock_dir = main_repo / KAZE_DIR / LOCK_SUBDIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = _host_lock_dir()
    paths: list[Path] = []
    for gid in sorted(set(gpu_ids)):
        for p in (tmp_dir / f"kaze-gpu{gid}.lock", lock_dir / f"gpu{gid}.lock"):
            _touch_lockfile(p)
            paths.append(p)
    if host_bench:
        hb = lock_dir / "host_bench.lock"
        _touch_lockfile(hb)
        paths.append(hb)
    return sorted(set(paths), key=lambda p: str(p))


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


def peek_locks(repo: Path, gpu_ids: list[int], host_bench: bool = False) -> dict[str, Any]:
    """Non-blocking check reporting whether requested GPU/host locks are free."""
    paths = ensure_lockfiles(repo, gpu_ids, host_bench=host_bench)
    busy: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        with _LOCK_TABLE_GUARD:
            if _HELD_LOCKS.get(str(p), 0) > 0:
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
    """Acquire canonical sorted GPU (+ optional host_bench) locks with safe same-process re-entrancy."""
    paths = ensure_lockfiles(repo, gpu_ids, host_bench=host_bench)
    req_keys = [str(p) for p in paths]

    with _LOCK_TABLE_GUARD:
        held_now = {k for k, cnt in _HELD_LOCKS.items() if cnt > 0}
        to_acquire = [p for p in paths if str(p) not in held_now]
        if to_acquire and held_now:
            # Forbid out-of-order nested lock upgrade (prevents AB-BA deadlock).
            max_held = max(held_now)
            for p in to_acquire:
                if str(p) < max_held:
                    raise RuntimeError(
                        f"Lock order inversion: cannot acquire `{p}` while holding higher-ordered lock `{max_held}`."
                    )

    acquired_fds: list[tuple[str, int]] = []
    reentered_keys: list[str] = []
    try:
        for p in paths:
            key = str(p)
            with _LOCK_TABLE_GUARD:
                if _HELD_LOCKS.get(key, 0) > 0:
                    _HELD_LOCKS[key] += 1
                    reentered_keys.append(key)
                    continue
            fd = _acquire_one(p, wait_timeout)
            with _LOCK_TABLE_GUARD:
                _HELD_LOCKS[key] = _HELD_LOCKS.get(key, 0) + 1
            acquired_fds.append((key, fd))
        yield paths
    finally:
        with _LOCK_TABLE_GUARD:
            for key in reversed(reentered_keys):
                _HELD_LOCKS[key] = max(0, _HELD_LOCKS.get(key, 1) - 1)
                if _HELD_LOCKS[key] == 0:
                    _HELD_LOCKS.pop(key, None)
            for key, fd in reversed(acquired_fds):
                _HELD_LOCKS[key] = max(0, _HELD_LOCKS.get(key, 1) - 1)
                if _HELD_LOCKS[key] == 0:
                    _HELD_LOCKS.pop(key, None)
                _release_one(fd)


def query_gpu_processes(gpu_ids: list[int]) -> dict[str, Any]:
    """Fail-closed query of external compute processes scoped strictly to `gpu_ids`."""
    cmd = ["nvidia-smi"]
    if gpu_ids:
        cmd += ["-i", ",".join(str(g) for g in gpu_ids)]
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
        with acquire_lease(repo, gpu_ids, host_bench=host_bench, wait_timeout=wait_timeout):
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
                        time.sleep(min(2.0, max(0.05, idle_deadline - time.monotonic())))
                        continue
                    if not info.get("processes"):
                        break
                    if idle_deadline is None or time.monotonic() >= idle_deadline:
                        sys.stderr.write(
                            f"[kaze-kit lock] external GPU processes active: {json.dumps(info['processes'])}\n"
                        )
                        return EXIT_BUSY
                    time.sleep(min(2.0, max(0.05, idle_deadline - time.monotonic())))

            popen_kwargs: dict[str, Any] = {"env": strip_lease_env()}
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
