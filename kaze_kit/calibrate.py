#!/usr/bin/env python3
"""Calibrate practical GPU hardware ceilings once per machine -> hw_profile.json.

Runs isolated child processes with cold L2 flush (>= 8x L2) to measure:
  1. Practical VRAM bandwidth across R/W ratios (0R/100W .. 100R/0W) & working-set sweep
  2. Practical Tensor Core GEMM TFLOPS/TOPS across M shapes via built-in cuBLASLt
     (BF16, FP16, INT8 IMMA, FP8 fast-accum on SM89+, and native NVFP4 E2M1 +
     VEC16_UE4M3 on SM100+ / CUDA 12.8+) and optionally cutlass_profiler
  3. CUDA Graph per-node / standalone launch overhead, L2/VRAM gather ceilings,
     and sustained Tensor Core TDP SM clock
  4. Optional nvbandwidth (D2D/H2D/D2H) and nccl-tests (AllReduce alpha/algbw/busbw)

Supports discrete GDDR/HBM GPUs and unified-memory (UMA / aarch64) devices with
zero hardcoded SM assumptions. Pairs with `kaze-edge calibrate` (`machine.toml`)
for full four-engine (`GPU || PCIe || CPU || NVMe`) system roofline analysis.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

if not __package__:  # Preserve the direct script entry point.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kaze_kit.lock import visible_gpu_selectors

HERE = Path(__file__).resolve().parent
MICROBENCH_DIR = HERE / "microbench"


def run(cmd: list[str], *, timeout: int = 300, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def _fallback_smi_info() -> dict:
    return {
        "name": "unknown",
        "compute_cap": "unknown",
        "sm_arch": "native",
        "driver_version": "unknown",
        "vram_mib": None,
        "boost_sm_clock_mhz": None,
        "idle_sm_clock_mhz": None,
        "power_limit_w": None,
        "idle_temp_c": None,
        "nvidia_smi_available": False,
    }


def query_nvidia_smi(gpu: int | str) -> dict:
    fields = [
        "name",
        "compute_cap",
        "memory.total",
        "clocks.max.sm",
        "clocks.sm",
        "power.limit",
        "power.draw",
        "temperature.gpu",
        "driver_version",
    ]
    if shutil.which("nvidia-smi") is None:
        print(
            "warn: nvidia-smi not found on PATH; falling back to -arch=native and runtime CUDA metadata",
            file=sys.stderr,
        )
        return _fallback_smi_info()
    try:
        r = run(
            ["nvidia-smi", "-i", str(gpu), f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(
            f"warn: nvidia-smi failed ({exc}); falling back to -arch=native and runtime CUDA metadata",
            file=sys.stderr,
        )
        return _fallback_smi_info()
    if r.returncode != 0 or not r.stdout.strip():
        print(
            f"warn: nvidia-smi unavailable ({r.stderr.strip() or f'exit={r.returncode}'}); "
            "falling back to -arch=native and runtime CUDA metadata",
            file=sys.stderr,
        )
        return _fallback_smi_info()
    vals = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    d = dict(zip(fields, vals))

    def flt(k: str) -> float | None:
        raw = d.get(k, "")
        if not raw or "N/A" in raw or "Not Supported" in raw:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    cc = d.get("compute_cap", "").strip()
    sm_arch = ("sm_" + cc.replace(".", "")) if cc and "." in cc else "native"

    return {
        "name": d.get("name", "unknown") or "unknown",
        "compute_cap": cc or "unknown",
        "sm_arch": sm_arch,
        "driver_version": d.get("driver_version", "unknown") or "unknown",
        "vram_mib": flt("memory.total"),
        "boost_sm_clock_mhz": flt("clocks.max.sm"),
        "idle_sm_clock_mhz": flt("clocks.sm"),
        "power_limit_w": flt("power.limit"),
        "idle_temp_c": flt("temperature.gpu"),
        "nvidia_smi_available": True,
    }


def _cuda_lib_rpath_flags(nvcc: str) -> list[str]:
    """Return `-Xlinker,-rpath,<dir>` flags for CUDA shared libraries next to `nvcc`."""
    nvcc_resolved = shutil.which(nvcc) or nvcc
    nvcc_path = Path(nvcc_resolved).resolve()
    cuda_root = nvcc_path.parent.parent
    flags: list[str] = []
    seen: set[Path] = set()
    for rel in ("lib64", "targets/sbsa-linux/lib", "targets/x86_64-linux/lib", "lib"):
        cand = cuda_root / rel
        if cand.is_dir() and cand not in seen:
            seen.add(cand)
            flags.extend(["-L", str(cand), "-Xlinker", f"-rpath,{cand}"])
    return flags


def compile_microbench(
    nvcc: str,
    src: Path,
    out: Path,
    sm_arch: str,
    extra_flags: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> None:
    candidates: list[str] = [sm_arch]
    m_sm = re.fullmatch(r"sm_(\d+)([1-9])", sm_arch)
    if m_sm:
        major_zero = f"sm_{m_sm.group(1)}0"
        if major_zero not in candidates:
            candidates.append(major_zero)
    if "native" not in candidates:
        candidates.append("native")

    last_err = ""
    last_cmd: list[str] = []
    for idx, arch in enumerate(candidates):
        arch_flag = "-arch=native" if arch == "native" else f"-arch={arch}"
        cmd = [nvcc, "-O3", arch_flag, str(src), *(extra_flags or []), "-o", str(out)]
        last_cmd = cmd
        r = run(cmd, timeout=180, env=env)
        if r.returncode == 0:
            return
        last_err = r.stderr
        if idx + 1 < len(candidates) and "unsupported gpu architecture" in last_err.lower():
            print(
                f"warn: nvcc rejected -arch={arch} for {src.name}; retrying with -arch={candidates[idx + 1]}",
                file=sys.stderr,
            )
            continue
        break
    raise RuntimeError(f"nvcc failed ({' '.join(last_cmd)}):\n{last_err}")


def sample_tdp_clock(
    burn_cmd: list[str],
    gpu: int | str,
    env: dict[str, str],
    burn_source: str,
    *,
    poll_nvidia_smi: bool = True,
) -> dict:
    proc = subprocess.Popen(
        burn_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    clocks, powers, temps = [], [], []
    t_start = time.monotonic()
    can_poll = poll_nvidia_smi and shutil.which("nvidia-smi") is not None
    try:
        while proc.poll() is None:
            if can_poll and time.monotonic() - t_start > 0.35:
                try:
                    r = run(
                        [
                            "nvidia-smi",
                            "-i",
                            str(gpu),
                            "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=10,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    can_poll = False
                    time.sleep(0.15)
                    continue
                if r.returncode == 0 and r.stdout.strip():
                    parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 1:
                        try:
                            clocks.append(float(parts[0]))
                        except ValueError:
                            pass
                    if len(parts) >= 2:
                        try:
                            powers.append(float(parts[1]))
                        except ValueError:
                            pass
                    if len(parts) >= 3:
                        try:
                            temps.append(float(parts[2]))
                        except ValueError:
                            pass
            time.sleep(0.15)
        out, err = proc.communicate(timeout=30)
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"tdp burn failed ({burn_source}): {err.strip() or out.strip()}")
    if out.strip():
        try:
            payload = json.loads(out.strip().splitlines()[-1])
            if isinstance(payload, dict) and payload.get("ok") is False:
                raise RuntimeError(f"tdp burn reported ok=false ({burn_source}): {out.strip()}")
        except json.JSONDecodeError:
            pass
    return {
        "burn_source": burn_source,
        "sustained_sm_clock_mhz": round(statistics.median(clocks), 1) if clocks else None,
        "sustained_power_w": round(statistics.median(powers), 1) if powers else None,
        "sustained_temp_c": round(statistics.median(temps), 1) if temps else None,
        "samples": len(clocks),
    }


def _is_nvfp4_csv_row(row: dict[str, str]) -> bool:
    """Return True iff a cutlass_profiler CSV row is NVFP4 (ue4m3, sf_vec_size=16), never MXFP4 (ue8m0)."""
    sfa = (row.get("SFA") or row.get("sf_a") or row.get("ElementSFA") or "").strip().lower()
    sfb = (row.get("SFB") or row.get("sf_b") or row.get("ElementSFB") or "").strip().lower()
    sf_vec = (row.get("sf_vec_size") or row.get("SFVecSize") or "").strip()
    op = (row.get("Operation") or "").strip().lower()

    if "ue8m0" in sfa or "ue8m0" in sfb or "ue8m0" in op or "mxf4" in op or "mxfp4" in op:
        return False
    if sf_vec and sf_vec != "16":
        return False
    if "ue4m3" in sfa or "ue4m3" in sfb or "ue4m3" in op or "nvf4" in op or "nvfp4" in op:
        return True
    return sf_vec == "16"


def probe_cutlass(
    profiler: str,
    env: dict[str, str],
    m_list: list[int],
    n: int,
    k: int,
    dtypes: list[str],
) -> dict:
    # dtype -> (operation, A element, B element, C/D element, accumulator).
    # C/D is None for block-scaled ops: the kernel supplies them.
    dtype_map = {
        "bf16": ("Gemm", "bf16", "bf16", "bf16", "f32"),
        "fp16": ("Gemm", "f16", "f16", "f16", "f32"),
        "int8": ("Gemm", "s8", "s8", "s32", "s32"),
        "fp8": ("Gemm", "fe4m3", "fe4m3", "bf16", "f32"),
        "nvfp4": ("block_scaled_gemm", "fe2m1", "fe2m1", None, None),
    }
    nvfp4_extra_flags = ["--SFA=ue4m3", "--SFB=ue4m3", "--sf_vec_size=16"]
    results: dict[str, dict[str, list[dict]]] = {}
    for dt in dtypes:
        if dt not in dtype_map:
            continue
        op, ta, tb, tc, acc = dtype_map[dt]
        rows = []
        for m in m_list:
            cmd = [
                profiler,
                f"--operation={op}",
                f"--A={ta}:row",
                f"--B={tb}:column",
            ]
            if dt == "nvfp4":
                cmd += nvfp4_extra_flags
            if tc:
                cmd += [f"--C={tc}:*", f"--D={tc}:*"]
            if acc:
                cmd += [f"--accumulator-type={acc}"]
            cmd += [
                f"--m={m}",
                f"--n={n}",
                f"--k={k}",
                "--verification-enabled=false",
                "--warmup-iterations=5",
                "--profiling-iterations=20",
                "--sleep-duration=0",
                "--workspace-count=0",
            ]
            l2_flush = "cold"
            try:
                r = run(cmd, timeout=180, env=env)
                if r.returncode != 0 and dt == "nvfp4":
                    err_low = (r.stderr + r.stdout).lower()
                    if any(tok in err_low for tok in ("sfa", "sfb", "sf_vec_size", "invalid", "unknown", "unrecognized")):
                        print(
                            "warn: cutlass_profiler rejected --SFA=ue4m3/--sf_vec_size=16; "
                            "retrying with CSV-level NVFP4 (ue4m3) filtering only",
                            file=sys.stderr,
                        )
                        cmd = [c for c in cmd if c not in nvfp4_extra_flags]
                        r = run(cmd, timeout=180, env=env)
                if r.returncode != 0 and "workspace-count" in (r.stderr + r.stdout).lower():
                    l2_flush = "warm"
                    r = run([c for c in cmd if c != "--workspace-count=0"], timeout=180, env=env)
            except subprocess.TimeoutExpired:
                print(
                    f"warn: cutlass_profiler timed out for dtype={dt} M={m} N={n} K={k}",
                    file=sys.stderr,
                )
                continue
            except OSError as exc:
                print(
                    f"warn: cutlass_profiler launch failed for dtype={dt} M={m}: {exc}",
                    file=sys.stderr,
                )
                continue
            best_gflops = 0.0
            best_op = ""
            skipped_non_nvfp4 = 0
            if r.returncode != 0:
                err_tail = (r.stderr or r.stdout or "").strip().splitlines()
                tail_msg = err_tail[-1] if err_tail else f"exit={r.returncode}"
                print(
                    f"warn: cutlass_profiler failed for dtype={dt} M={m} N={n} K={k}: {tail_msg}",
                    file=sys.stderr,
                )
            else:
                stdout = r.stdout
                marker = stdout.find("CSV Results:")
                if marker >= 0:
                    stdout = stdout[marker:]
                csv_lines = [ln for ln in stdout.splitlines() if "," in ln]
                if len(csv_lines) >= 2:
                    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
                    for row in reader:
                        if dt == "nvfp4" and not _is_nvfp4_csv_row(row):
                            skipped_non_nvfp4 += 1
                            continue
                        gflops_s = row.get("GFLOPs") or row.get("GFLOP/s") or ""
                        try:
                            gf = float(gflops_s)
                        except ValueError:
                            continue
                        if gf > best_gflops:
                            best_gflops = gf
                            best_op = row.get("Operation", "")
            if best_gflops > 0:
                rows.append(
                    {
                        "m": m,
                        "n": n,
                        "k": k,
                        "tflops": round(best_gflops / 1e3, 2),
                        "kernel": best_op,
                        "source": "cutlass_profiler",
                        "l2_flush": l2_flush,
                    }
                )
            elif dt == "nvfp4" and skipped_non_nvfp4 > 0:
                print(
                    f"warn: cutlass_profiler returned {skipped_non_nvfp4} block-scaled rows for M={m}, "
                    f"none matching NVFP4 (ue4m3, sf_vec_size=16); skipping MXFP4 rows",
                    file=sys.stderr,
                )
        if rows:
            results[dt] = {"gemm": rows}
    return results


def merge_gemm_sol(base: dict, extra: dict) -> dict:
    """Merge GEMM sweeps while preventing warm-L2 entries from overwriting cold-L2 entries."""
    merged = json.loads(json.dumps(base))
    for dt, classes in extra.items():
        dst_classes = merged.setdefault(dt, {})
        for op_cls, rows in classes.items():
            by_m = {int(r["m"]): r for r in dst_classes.get(op_cls, [])}
            for r in rows:
                m = int(r["m"])
                if m not in by_m:
                    by_m[m] = r
                    continue
                old = by_m[m]
                old_warm = str(old.get("l2_flush") or "cold").lower() == "warm"
                new_warm = str(r.get("l2_flush") or "cold").lower() == "warm"
                if not old_warm and new_warm:
                    # Keep cold-L2 measurement over warm-L2 measurement for the same (dtype, M).
                    continue
                if (old_warm and not new_warm) or float(r["tflops"]) > float(old["tflops"]):
                    by_m[m] = r
            dst_classes[op_cls] = [by_m[m] for m in sorted(by_m)]
    return merged


def probe_nvbandwidth(tool: str, env: dict[str, str]) -> dict:
    tests = [
        "device_to_device_memcpy_read_ce",
        "host_to_device_memcpy_ce",
        "device_to_host_memcpy_ce",
    ]
    out: dict[str, float] = {}
    for t in tests:
        try:
            r = run([tool, "-t", t], timeout=120, env=env)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode != 0:
            continue
        m = re.search(r"SUM\s+[\w_]+\s+([\d.]+)", r.stdout)
        if m:
            out[t] = round(float(m.group(1)), 2)
    return out


def parse_nccl_stdout(stdout: str, n_gpus: int) -> dict:
    """Header-aware parser for `nccl-tests` (handles both with and without `root` column)."""
    points = []
    time_idx = 5
    algbw_idx = 6
    busbw_idx = 7
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "algbw" in stripped and "busbw" in stripped:
            hdr = stripped.lstrip("#").split()
            for i, tok in enumerate(hdr):
                tl = tok.lower()
                if tl == "time":
                    time_idx = i
                    break
            for i, tok in enumerate(hdr):
                tl = tok.lower()
                if tl == "algbw":
                    algbw_idx = i
                    break
            for i, tok in enumerate(hdr):
                tl = tok.lower()
                if tl == "busbw":
                    busbw_idx = i
                    break
            continue
        if not stripped or stripped.startswith("#"):
            continue
        toks = stripped.split()
        if len(toks) <= max(time_idx, algbw_idx, busbw_idx):
            continue
        try:
            size_b = int(toks[0])
            t_us = float(toks[time_idx])
            algbw = float(toks[algbw_idx])
            busbw = float(toks[busbw_idx])
        except ValueError:
            continue
        points.append({"bytes": size_b, "time_us": t_us, "algbw_gbps": algbw, "busbw_gbps": busbw})
    if not points:
        return {"n_gpus": int(n_gpus), "points": []}
    alpha_us = min(p["time_us"] for p in points[:3])
    beta_algbw = max(p["algbw_gbps"] for p in points)
    beta_busbw = max(p["busbw_gbps"] for p in points)
    return {
        "n_gpus": int(n_gpus),
        "alpha_us": round(alpha_us, 2),
        "beta_algbw_gbps": round(beta_algbw, 2),
        "beta_busbw_gbps": round(beta_busbw, 2),
        "points": points,
    }


def probe_nccl(tool: str, n_gpus: int, env: dict[str, str]) -> dict:
    try:
        r = run([tool, "-b", "4K", "-e", "256M", "-f", "2", "-g", str(n_gpus)], timeout=180, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"n_gpus": int(n_gpus), "error": str(exc)[-200:]}
    if r.returncode != 0:
        return {"n_gpus": int(n_gpus), "error": r.stderr.strip()[-200:]}
    return parse_nccl_stdout(r.stdout, n_gpus)


def build_rw_map(entries: list[dict]) -> dict[str, float]:
    """Build read-fraction -> GB/s map from streaming kernel entries, excluding memset."""
    by_frac: dict[float, float] = {}
    for e in entries:
        name = str(e.get("name") or "").lower()
        if "memset" in name:
            continue
        f = round(float(e["read_frac"]), 3)
        by_frac[f] = max(by_frac.get(f, 0.0), float(e["p50_gbps"]))
    return {f"{k:.3f}": round(v, 2) for k, v in sorted(by_frac.items())}


def _default_cuda_tool(name: str, env_var: str | None = None) -> str:
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / name
        if cand.is_file():
            return str(cand)
    return shutil.which(name) or name


def add_calibrate_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (default: 0)")
    ap.add_argument("--out", type=Path, default=Path(".kaze/hw_profile.json"), help="Output hw_profile.json path")
    ap.add_argument("--nvcc", default=_default_cuda_tool("nvcc", "NVCC"))
    ap.add_argument("--mib", type=int, default=512, help="Bandwidth buffer size in MiB (default: 512)")
    ap.add_argument("--iters", type=int, default=20, help="Timed iterations per bandwidth test")
    ap.add_argument("--burn-ms", type=int, default=2000, help="Sustained TDP clock burn duration in ms")
    ap.add_argument("--lock-clock", type=int, default=0, help="Optional fixed SM clock MHz (best-effort, restored after)")
    ap.add_argument("--skip-gemm", action="store_true", help="Skip built-in cuBLASLt GEMM sweep")
    ap.add_argument("--skip-cutlass", action="store_true", help="Skip cutlass_profiler even if installed")
    ap.add_argument("--gemm-m", default="16,32,64,128,256,512,2048,8192", help="Comma-separated M sweep")
    ap.add_argument("--gemm-nk", default="4096,4096", help="N,K dimensions for GEMM sweep")
    ap.add_argument(
        "--dtypes",
        default="bf16,fp16,int8,fp8",
        help="Comma-separated GEMM dtypes (cuBLASLt: bf16,fp16,int8,fp8, plus auto nvfp4 on SM100+)",
    )
    ap.add_argument("--nccl-gpus", type=int, default=0, help="Run nccl-tests all_reduce_perf over N GPUs if > 1")


def run_calibrate(args: argparse.Namespace) -> int:

    selector = visible_gpu_selectors([args.gpu])[0]
    smi = query_nvidia_smi(selector)
    has_smi = bool(smi.pop("nvidia_smi_available", True))
    sm_arch = smi["sm_arch"]
    gn, gk = (int(x) for x in args.gemm_nk.split(","))
    child_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": selector,
    }

    locked = False
    if args.lock_clock > 0:
        if has_smi:
            try:
                lr = run(["nvidia-smi", "-i", selector, "-lgc", f"{args.lock_clock},{args.lock_clock}"], timeout=30)
                if lr.returncode == 0:
                    locked = True
                else:
                    print(f"warn: could not lock clock (needs root/CAP_SYS_ADMIN): {lr.stderr.strip()}", file=sys.stderr)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"warn: could not lock clock: {exc}", file=sys.stderr)
        else:
            print("warn: --lock-clock ignored because nvidia-smi is unavailable", file=sys.stderr)

    try:
        with tempfile.TemporaryDirectory(prefix="kaze-roofline-") as tmp:
            tmp_dir = Path(tmp)
            bw_bin = tmp_dir / "bw_bench"
            ma_bin = tmp_dir / "microarch_bench"
            gm_bin = tmp_dir / "gemm_bench"

            print(f"[1/5] Compiling microbenchmarks for {smi['name']} ({sm_arch})...", file=sys.stderr)
            compile_microbench(args.nvcc, MICROBENCH_DIR / "bw_bench.cu", bw_bin, sm_arch, env=child_env)
            compile_microbench(args.nvcc, MICROBENCH_DIR / "microarch_bench.cu", ma_bin, sm_arch, env=child_env)

            gemm_available = False
            if not args.skip_gemm:
                try:
                    gemm_flags = [*_cuda_lib_rpath_flags(args.nvcc), "-lcublasLt"]
                    compile_microbench(
                        args.nvcc, MICROBENCH_DIR / "gemm_bench.cu", gm_bin, sm_arch, gemm_flags, env=child_env
                    )
                    gemm_available = True
                except RuntimeError as exc:
                    print(f"warn: cuBLASLt gemm_bench unavailable ({exc}); skipping built-in GEMM sweep", file=sys.stderr)

            print("[2/5] Measuring VRAM R/W-ratio bandwidth & working-set sweep (cold L2)...", file=sys.stderr)
            r_bw = run([str(bw_bin), "--gpu", "0", "--mib", str(args.mib), "--iters", str(args.iters)], env=child_env)
            if r_bw.returncode != 0:
                raise RuntimeError(f"bw_bench failed:\n{r_bw.stderr}")
            try:
                bw_data = json.loads(r_bw.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"bw_bench emitted invalid JSON: {exc}") from exc

            # Fallback for UMA / aarch64 / nvidia-smi-less containers using CUDA runtime metadata.
            if smi["name"] == "unknown" and bw_data.get("device"):
                smi["name"] = str(bw_data["device"])
            if smi["vram_mib"] is None and bw_data.get("total_vram_bytes"):
                smi["vram_mib"] = round(float(bw_data["total_vram_bytes"]) / (1024.0 * 1024.0), 1)
            if smi["compute_cap"] == "unknown" and bw_data.get("compute_cap"):
                smi["compute_cap"] = bw_data["compute_cap"]
                smi["sm_arch"] = "sm_" + bw_data["compute_cap"].replace(".", "")
            if smi["boost_sm_clock_mhz"] is None and bw_data.get("clock_rate_mhz"):
                clk_val = float(bw_data["clock_rate_mhz"])
                if clk_val > 0:
                    smi["boost_sm_clock_mhz"] = round(clk_val, 1)

            # Auto-include nvfp4 on Blackwell+ (SM >= 100) for both cuBLASLt gemm_bench and cutlass_profiler.
            effective_dtypes = [x.strip() for x in (args.dtypes or "").split(",") if x.strip()]
            sm_num_m = re.search(r"sm_(\d+)", smi.get("sm_arch", ""))
            if sm_num_m and int(sm_num_m.group(1)) >= 100 and "nvfp4" not in effective_dtypes:
                effective_dtypes.append("nvfp4")

            gemm_sol: dict = {}
            if gemm_available:
                print(f"[3/5] Sweeping cuBLASLt Tensor Core GEMM (M={args.gemm_m}, N={gn}, K={gk})...", file=sys.stderr)
                def _run_gemm_sweep(dtypes_list: list[str]) -> dict | None:
                    cmd = [str(gm_bin), "--gpu", "0", "--m-list", args.gemm_m, "--n", str(gn), "--k", str(gk)]
                    if dtypes_list:
                        cmd += ["--dtypes", ",".join(dtypes_list)]
                    proc = run(cmd, timeout=300, env=child_env)
                    if proc.returncode == 0 and proc.stdout.strip():
                        try:
                            return json.loads(proc.stdout).get("gemm_sol_tflops", {})
                        except json.JSONDecodeError as exc:
                            print(f"warn: gemm_bench emitted invalid JSON ({exc})", file=sys.stderr)
                            return None
                    print(f"warn: gemm_bench failed: {proc.stderr.strip()}", file=sys.stderr)
                    return None

                parsed_gemm = _run_gemm_sweep(effective_dtypes)
                if parsed_gemm is None and "nvfp4" in effective_dtypes:
                    fallback_dtypes = [d for d in effective_dtypes if d != "nvfp4"]
                    if fallback_dtypes:
                        print("warn: retrying cuBLASLt GEMM sweep without nvfp4...", file=sys.stderr)
                        parsed_gemm = _run_gemm_sweep(fallback_dtypes)
                gemm_sol = parsed_gemm or {}
            else:
                print("[3/5] Skipping built-in cuBLASLt GEMM sweep.", file=sys.stderr)

            print("[4/5] Measuring launch/graph overhead, gather ceiling & sustained TDP clock...", file=sys.stderr)
            r_ma = run([str(ma_bin), "--gpu", "0"], env=child_env)
            if r_ma.returncode != 0:
                raise RuntimeError(f"microarch_bench failed:\n{r_ma.stderr}")
            try:
                ma_data = json.loads(r_ma.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"microarch_bench emitted invalid JSON: {exc}") from exc

            # Prefer Tensor Core GEMM burn for realistic TDP clock; fall back to FP32 burn only when
            # gemm_bench fails or nvidia-smi actually supports live clock polling yet saw 0 samples.
            can_poll_clocks = has_smi and (smi.get("idle_sm_clock_mhz") is not None)
            tdp_data: dict | None = None
            if gemm_available:
                try:
                    cand_tdp = sample_tdp_clock(
                        [str(gm_bin), "--gpu", "0", "--n", str(gn), "--k", str(gk), "--burn-ms", str(args.burn_ms)],
                        selector,
                        child_env,
                        "cublasLt_tensor_core",
                        poll_nvidia_smi=can_poll_clocks,
                    )
                    if not can_poll_clocks or (cand_tdp.get("samples", 0) > 0 and cand_tdp.get("sustained_sm_clock_mhz") is not None):
                        tdp_data = cand_tdp
                    else:
                        print(
                            "warn: gemm_bench TDP burn recorded 0 clock samples; falling back to microarch_bench FP32 burn",
                            file=sys.stderr,
                        )
                except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
                    print(
                        f"warn: gemm_bench TDP burn failed ({exc}); falling back to microarch_bench FP32 burn",
                        file=sys.stderr,
                    )
            if tdp_data is None:
                tdp_data = sample_tdp_clock(
                    [str(ma_bin), "--gpu", "0", "--burn-ms", str(args.burn_ms)],
                    selector,
                    child_env,
                    "fp32_fma",
                    poll_nvidia_smi=can_poll_clocks,
                )

            sustained_mhz = tdp_data["sustained_sm_clock_mhz"] or smi["boost_sm_clock_mhz"]
            boost_mhz = smi["boost_sm_clock_mhz"]
            clock_ratio = round(sustained_mhz / boost_mhz, 3) if sustained_mhz and boost_mhz else 1.0
            gather_l2_gops = ma_data["gather_l2_gops"]
            sm_count = bw_data["sm_count"]
            if sustained_mhz and gather_l2_gops > 0:
                elem_cycles = (sm_count * (sustained_mhz / 1e3)) / gather_l2_gops
                ma_data["gather_l2_cycles_per_elem_per_sm"] = round(elem_cycles, 2)
                ma_data["gather_l2_cycles_per_warp_per_sm"] = round(elem_cycles * 32.0, 1)

            print("[5/5] Probing optional NVIDIA tools (cutlass_profiler, nvbandwidth, nccl-tests)...", file=sys.stderr)
            tools_status: dict[str, bool] = {"cublasLt_gemm_bench": gemm_available}

            cutlass_bin = shutil.which("cutlass_profiler")
            if cutlass_bin and not args.skip_cutlass:
                tools_status["cutlass_profiler"] = True
                m_list = [int(x) for x in args.gemm_m.split(",") if x.strip()]
                cutlass_sol = probe_cutlass(cutlass_bin, child_env, m_list, gn, gk, effective_dtypes)
                gemm_sol = merge_gemm_sol(gemm_sol, cutlass_sol)
            else:
                tools_status["cutlass_profiler"] = False

            nvbw_bin = shutil.which("nvbandwidth")
            nvbw_data: dict = {}
            if nvbw_bin:
                tools_status["nvbandwidth"] = True
                nvbw_data = probe_nvbandwidth(nvbw_bin, child_env)
            else:
                tools_status["nvbandwidth"] = False

            nccl_bin = shutil.which("all_reduce_perf")
            nccl_data: dict = {}
            if nccl_bin and args.nccl_gpus > 1:
                tools_status["nccl_tests"] = True
                nccl_data = probe_nccl(nccl_bin, args.nccl_gpus, os.environ.copy())
            else:
                tools_status["nccl_tests"] = False

        rw_map = build_rw_map(bw_data["vram_bw_by_rw"])
        l2_bytes = int(bw_data["l2_bytes"])
        flush_bytes = int(bw_data.get("flush_bytes", 0))
        flush_warning = None
        if bw_data.get("l2_flush_valid") is False or (flush_bytes > 0 and flush_bytes < 2 * l2_bytes):
            flush_warning = (
                f"flush_bytes ({flush_bytes}) < 2*l2_bytes ({2 * l2_bytes}); cold-L2 measurements may be L2-warm."
            )
            print(f"warn: {flush_warning}", file=sys.stderr)
        profile = {
            "schema_version": 1,
            "calibrated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": {
                **smi,
                "sm_count": bw_data["sm_count"],
                "l2_bytes": l2_bytes,
                "flush_bytes": flush_bytes,
                "working_bytes": int(bw_data.get("working_bytes", 0)),
                "flush_warning": flush_warning,
                "integrated": bool(bw_data.get("integrated", False)),
                "memory_bus_width_bits": bw_data.get("memory_bus_width_bits"),
                "clock_locked_mhz": args.lock_clock if locked else None,
                "sustained_tdp": tdp_data,
                "clock_throttle_ratio": clock_ratio,
            },
            "vram_bw_by_rw_gbps": rw_map,
            "vram_bw_detail": bw_data["vram_bw_by_rw"],
            "working_set_sweep": bw_data["working_set_sweep"],
            "microarch": ma_data,
            "gemm_sol_tflops": gemm_sol,
            "nvbandwidth_gbps": nvbw_data,
            "nccl_allreduce": nccl_data,
            "optional_tools_found": tools_status,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

        gemm_summary = []
        for dt, cls_map in gemm_sol.items():
            pts = cls_map.get("gemm", [])
            if pts:
                by_m = {int(p["m"]): p["tflops"] for p in pts}
                m64 = by_m.get(64)
                m128 = by_m.get(128)
                peak = max(p["tflops"] for p in pts)
                detail = f"{dt}:peak={peak}"
                if m64 is not None and m128 is not None:
                    detail += f"(M64={m64},M128={m128})"
                gemm_summary.append(detail)
        print(
            f"Calibrated {smi['name']} ({smi['sm_arch']}, {sm_count} SMs, "
            f"L2 {bw_data['l2_bytes'] // (1024 * 1024)} MiB) -> {args.out}\n"
            f"  VRAM practical: read={rw_map.get('1.000')} GB/s · rw50={rw_map.get('0.500')} GB/s · write={rw_map.get('0.000')} GB/s\n"
            f"  GEMM practical (TFLOPS): {' · '.join(gemm_summary) or 'none'}\n"
            f"  Overhead: graph_node={ma_data['graph_node_overhead_us']} us · launch={ma_data['launch_overhead_us']} us · "
            f"gather_l2={ma_data['gather_l2_gops']} Gops/s · sustained_clk={sustained_mhz} MHz ({tdp_data['burn_source']})",
            file=sys.stderr,
        )
        return 0
    finally:
        if locked:
            try:
                run(["nvidia-smi", "-i", selector, "-rgc"], timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate practical GPU ceilings -> hw_profile.json")
    add_calibrate_args(ap)
    return run_calibrate(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
