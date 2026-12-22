"""Standardized zero-friction profiling CLIs: static-audit, nsys, ncu-compare & ncu-stalls.

Provides RFC-4180 CSV & `--page raw` wide/details NCU parsing, median multi-launch aggregation,
per-source-line stall hotspot extraction, SQLite interval-union NSYS bubble analysis, and
fail-closed GPU/CPU static audits.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
from typing import Any

# PTXAS register & local spill patterns (handles both entry kernels and non-inlined __device__ functions)
_PTXAS_FUNC_RE = re.compile(r"(?:Compiling entry function '([^']+)'|Function properties for\s+(\S+))")
_PTXAS_STACK_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_LMEM_RE = re.compile(r"(\d+)\s+bytes\s+lmem")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")

# CPU C-ABI forbidden heap/thread symbols
FORBIDDEN_CPU_SYMBOLS = (
    "malloc",
    "calloc",
    "realloc",
    "free",
    "posix_memalign",
    "aligned_alloc",
    "pthread_create",
    "omp_get_thread_num",
    "GOMP_parallel",
    "_Znwm",
    "_Znam",
)

SIMD_MNEMONIC_PATTERNS: dict[str, re.Pattern[str]] = {
    # Require 256-bit `ymm` register operands so scalar `vfmadd231ss %xmm...` never spoofs AVX2.
    "avx2": re.compile(r"\bymm\d+\b"),
    "avx_vnni": re.compile(r"\b(vpdpbusd|vpdpbusds|vpdpwssd|vpdpwssds)\b"),
    "avx512": re.compile(r"\bzmm\d+\b"),
    "avx512_vnni": re.compile(r"\b(vpdpbusd|vpdpbusds|vpdpwssd|vpdpwssds)\b.*\bzmm\d+\b"),
    "avx512_bf16": re.compile(r"\b(vdpbf16ps|vcvtneps2bf16|vcvtne2ps2bf16)\b"),
    "amx": re.compile(r"\b(tdpbf16ps|tdpbssd|tdpbusd|tdpbuud|tdpfp16ps|tileloadd)\b"),
    "neon": re.compile(r"\b(fmla|sdot|udot|usdot|bfmmla|bfdot|smmla|ummla|usmmla)\b|\bv\d+\.(?:16b|[248][bhsd])\b"),
    "dotprod": re.compile(r"\b(sdot|udot|usdot|sudot)\b"),
    "bf16": re.compile(r"\b(bfmmla|bfdot|bfmlalb|bfmlalt)\b"),
    "i8mm": re.compile(r"\b(smmla|ummla|usmmla|usdot|sudot)\b"),
    "sve": re.compile(r"\b(z\d+\.[bhsdq]|ptrue|whilel(?:t|o|e|s))\b"),
    # Genuine SVE2 instructions only (excluding plain SVE1 `z0.s`/`ptrue` and plain NEON `sdot`/`bfmmla`).
    "sve2": re.compile(
        r"\b(?:"
        r"(?:s|u|f|sqd|sqrd)(?:mlalb|mlalt|mlslb|mlslt)"
        r"|(?:s|u)(?:aba|abalb|abalt|qxtunb|qxtunt|qxtnb|qxtnt|mullb|mullt|adclb|adclt|sbclb|sbclt|hadd|rhadd|hsub)"
        r"|sqdmulh|sqrdmulh|sqrdmlah|sqrdmlsh|match|nmatch|histcnt|histseg|bdep|bext|bgrp|pmullb|pmullt|eor3|bcax|bsl1n|bsl2n|nbsl|xar"
        r")\b.*\bz\d+\.[bhsdq]\b"
        r"|\b(?:smmla|ummla|usmmla)\b.*\bz\d+\.[bhsdq]\b"
    ),
}

# Maps specialized SIMD tiers to their base vector-width family for FP32 / auto-vectorized audits.
SIMD_BASE_FAMILY: dict[str, str] = {
    "avx2": "avx2",
    "avx_vnni": "avx2",
    "avx512": "avx512",
    "avx512_vnni": "avx512",
    "avx512_bf16": "avx512",
    "amx": "avx512",
    "neon": "neon",
    "dotprod": "neon",
    "bf16": "neon",
    "i8mm": "neon",
    "sve": "sve",
    "sve2": "sve",
}

_TIME_UNIT_TO_US: dict[str, float] = {
    "ns": 1e-3,
    "nsec": 1e-3,
    "nsecond": 1e-3,
    "nanosecond": 1e-3,
    "us": 1.0,
    "usec": 1.0,
    "usecond": 1.0,
    "microsecond": 1.0,
    "ms": 1e3,
    "msec": 1e3,
    "msecond": 1e3,
    "millisecond": 1e3,
    "s": 1e6,
    "sec": 1e6,
    "second": 1e6,
}

# Canonical mapping from NCU `--page details` display names to raw counter names
_NCU_DISPLAY_ALIASES: dict[str, str] = {
    "duration": "gpu__time_duration.sum",
    "memory throughput": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram throughput": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "compute (sm) throughput": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
}

_STALL_AGG_MARKERS = ("all samples", "total", "not-issued", "not issued", "issued")


def _safe_float(raw: str) -> float | None:
    s = raw.replace(",", "").strip()
    if not s or s in (".", "-", "N/A", "nan", "inf"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def audit_ptxas_and_sass(
    ptxas_log: str = "",
    sass_text: str = "",
    forbidden_sass: list[str] | None = None,
    max_regs: int = 255,
    allow_spills: bool = False,
) -> dict[str, Any]:
    """Fail-closed static audit of GPU ptxas log and SASS disassembly."""
    violations: list[dict[str, Any]] = []
    kernels: list[dict[str, Any]] = []

    if not ptxas_log.strip() and not sass_text.strip():
        return {
            "pass": False,
            "kernels": [],
            "violations": [{"code": "EMPTY_AUDIT_INPUT", "detail": "Both ptxas_log and sass_text are empty."}],
        }
    if forbidden_sass and not sass_text.strip():
        violations.append({"code": "EMPTY_SASS_INPUT", "detail": "--forbid-sass requested but SASS input is empty."})

    cur_kernel = "<unknown>"
    cur_rec: dict[str, Any] | None = None

    for line in ptxas_log.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            cur_kernel = m_fn.group(1) or m_fn.group(2)
            cur_rec = {"kernel": cur_kernel, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "lmem_bytes": 0, "regs": 0}
            kernels.append(cur_rec)
            continue
        if cur_rec is None:
            continue
        m_st = _PTXAS_STACK_RE.search(line)
        if m_st:
            cur_rec["stack_bytes"] = int(m_st.group(1))
            cur_rec["spill_stores"] = int(m_st.group(2))
            cur_rec["spill_loads"] = int(m_st.group(3))
            if not allow_spills and (
                cur_rec["stack_bytes"] > 0 or cur_rec["spill_stores"] > 0 or cur_rec["spill_loads"] > 0
            ):
                violations.append(
                    {
                        "code": "SASS_LOCAL_SPILL",
                        "kernel": cur_kernel,
                        "detail": f"stack={cur_rec['stack_bytes']}B, spill_st={cur_rec['spill_stores']}B, spill_ld={cur_rec['spill_loads']}B",
                    }
                )
        m_lm = _PTXAS_LMEM_RE.search(line)
        if m_lm:
            lmem = int(m_lm.group(1))
            cur_rec["lmem_bytes"] = max(cur_rec["lmem_bytes"], lmem)
            if not allow_spills and lmem > 0:
                violations.append({"code": "SASS_LMEM_SPILL", "kernel": cur_kernel, "detail": f"lmem={lmem}B"})
        m_rg = _PTXAS_REGS_RE.search(line)
        if m_rg:
            cur_rec["regs"] = int(m_rg.group(1))
            if cur_rec["regs"] > max_regs:
                violations.append(
                    {"code": "REG_LIMIT_EXCEEDED", "kernel": cur_kernel, "detail": f"regs={cur_rec['regs']} > {max_regs}"}
                )

    if forbidden_sass and sass_text.strip():
        for pat in forbidden_sass:
            rx = re.compile(pat)
            hits = rx.findall(sass_text)
            if hits:
                violations.append({"code": "FORBIDDEN_SASS", "pattern": pat, "count": len(hits), "sample": hits[:5]})

    return {"pass": len(violations) == 0, "kernels": kernels, "violations": violations}


def audit_cpu_so_text(
    nm_output: str,
    objdump_output: str,
    expected_isa: str | None = None,
    forbidden_isa: list[str] | None = None,
    abi_symbol: str = "kaze_edge_cpu_abi_version",
    base_family: bool = False,
) -> dict[str, Any]:
    """Fail-closed static audit of `cpu_cabi` `.so` exports, heap/thread leaks, and ISA."""
    violations: list[dict[str, Any]] = []
    exported = set()
    undefined = set()
    for line in nm_output.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] in ("U", "w"):
            undefined.add(parts[1].split("@")[0])
        elif len(parts) >= 3 and parts[1] in ("T", "W"):
            exported.add(parts[2].split("@")[0])

    if abi_symbol not in exported:
        violations.append({"code": "MISSING_ABI_SYMBOL", "symbol": abi_symbol})

    for sym in FORBIDDEN_CPU_SYMBOLS:
        if sym in undefined:
            violations.append({"code": "FORBIDDEN_HOT_PATH_SYMBOL", "symbol": sym})

    if not objdump_output.strip():
        violations.append({"code": "EMPTY_OBJDUMP", "detail": "objdump disassembly output is empty."})

    # Preserve ALL columns from cols[2:] (mnemonic AND operands like z0.s / zmm0 / v0.4s),
    # stripping trailing `# ...` comments and `<symbol>` annotations so symbol names cannot spoof mnemonics.
    inst_lines = []
    for line in objdump_output.splitlines():
        if "\t" in line:
            cols = line.split("\t")
            if len(cols) >= 3:
                raw_inst = " ".join(c.strip() for c in cols[2:] if c.strip())
                raw_inst = re.sub(r"\s*#.*$", "", raw_inst)
                raw_inst = re.sub(r"<[^>]*>", "", raw_inst).strip()
                if raw_inst:
                    inst_lines.append(raw_inst)
    inst_blob = "\n".join(inst_lines) if inst_lines else objdump_output

    if expected_isa:
        if expected_isa not in SIMD_MNEMONIC_PATTERNS:
            violations.append({"code": "UNKNOWN_EXPECTED_ISA", "expected_isa": expected_isa})
        else:
            check_isa = SIMD_BASE_FAMILY.get(expected_isa, expected_isa) if base_family else expected_isa
            if not SIMD_MNEMONIC_PATTERNS[check_isa].search(inst_blob):
                violations.append({"code": "NO_EXPECTED_SIMD", "expected_isa": check_isa})

    for pat in forbidden_isa or []:
        rx = re.compile(pat)
        if rx.search(inst_blob):
            violations.append({"code": "FORBIDDEN_ISA_INST", "pattern": pat})

    return {
        "pass": len(violations) == 0,
        "abi_symbol_ok": abi_symbol in exported,
        "exported_count": len(exported),
        "violations": violations,
    }


def audit_cpu_so_file(
    so_path: Path,
    expected_isa: str | None = None,
    forbidden_isa: list[str] | None = None,
    base_family: bool = False,
) -> dict[str, Any]:
    nm = subprocess.run(
        ["nm", "-D", str(so_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    od = subprocess.run(
        ["objdump", "-d", str(so_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=60,
    )
    if nm.returncode != 0 or od.returncode != 0:
        return {
            "pass": False,
            "violations": [{"code": "TOOL_ERROR", "nm_rc": nm.returncode, "objdump_rc": od.returncode}],
        }
    return audit_cpu_so_text(
        nm.stdout,
        od.stdout,
        expected_isa=expected_isa,
        forbidden_isa=forbidden_isa,
        base_family=base_family,
    )


def _is_stall_metric(mname: str) -> bool:
    ml = mname.lower()
    return ("stall_" in ml) or ("stalled_" in ml) or ("stall " in ml)


def _canonicalize_ncu_metric(mname: str) -> str:
    return _NCU_DISPLAY_ALIASES.get(mname.strip().lower(), mname.strip())


def _normalize_duration_us(mname: str, val: float, unit: str) -> float:
    ul = unit.strip().lower()
    if ("time_duration" in mname.lower() or mname.strip().lower() == "duration") and ul in _TIME_UNIT_TO_US:
        return val * _TIME_UNIT_TO_US[ul]
    return val


def parse_ncu_metrics(raw_json_or_csv: str) -> dict[str, Any]:
    """Normalize NCU 2025/2026 JSON, tall details CSV, or wide `--page raw --csv` exports.

    Aggregates repeated kernel launches per `(Kernel Name, Grid Size, Block Size)` via median.
    """
    text = raw_json_or_csv.strip()
    if not text:
        return {"kernels": []}
    if text.startswith("{") or text.startswith("["):
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "kernels" in data:
                return data
            if isinstance(data, list):
                return {"kernels": data}
        except json.JSONDecodeError:
            pass  # Leading log lines like `[INFO] ...` -> fall through to CSV parser!

    # Locate the first CSV header line containing `Kernel Name`
    lines = text.splitlines()
    hdr_idx = None
    for idx, ln in enumerate(lines):
        if "Kernel Name" in ln and "," in ln and not ln.lstrip().startswith("=="):
            hdr_idx = idx
            break
    if hdr_idx is None:
        return {"kernels": []}

    csv_lines = [ln for ln in lines[hdr_idx:] if ln.strip() and not ln.lstrip().startswith("==")]
    if len(csv_lines) < 2:
        return {"kernels": []}

    rows = list(csv.reader(io.StringIO("\n".join(csv_lines))))
    if len(rows) < 2:
        return {"kernels": []}
    headers = [h.strip() for h in rows[0]]
    hdr_set = set(headers)

    # Accumulate lists of samples per `(kernel_key, metric)` -> median aggregation
    samples_metrics: dict[str, dict[str, list[float]]] = {}
    samples_stalls: dict[str, dict[str, list[float]]] = {}
    display_name: dict[str, str] = {}

    if "Metric Name" in hdr_set and "Metric Value" in hdr_set:
        # Tall CSV (`--page details --csv` or normalized tall export)
        h_k = headers.index("Kernel Name")
        h_m = headers.index("Metric Name")
        h_v = headers.index("Metric Value")
        h_u = headers.index("Metric Unit") if "Metric Unit" in hdr_set else -1
        h_g = headers.index("Grid Size") if "Grid Size" in hdr_set else -1
        h_b = headers.index("Block Size") if "Block Size" in hdr_set else -1
        for r in rows[1:]:
            if len(r) <= max(h_k, h_m, h_v):
                continue
            kname = r[h_k].strip()
            mname_raw = r[h_m].strip()
            val = _safe_float(r[h_v])
            if not kname or not mname_raw or val is None:
                continue
            unit = r[h_u].strip() if (h_u >= 0 and h_u < len(r)) else ""
            grid_s = r[h_g].strip() if (h_g >= 0 and h_g < len(r)) else ""
            blk_s = r[h_b].strip() if (h_b >= 0 and h_b < len(r)) else ""
            key = f"{kname} [{grid_s}x{blk_s}]" if (grid_s and blk_s) else kname
            display_name[key] = kname
            mname = _canonicalize_ncu_metric(mname_raw)
            val = _normalize_duration_us(mname, val, unit)
            target = samples_stalls if _is_stall_metric(mname) else samples_metrics
            target.setdefault(key, {}).setdefault(mname, []).append(val)
    else:
        # Wide `--page raw --csv` format: row[1] is typically the units row (blank ID / Kernel Name)
        h_k = headers.index("Kernel Name")
        h_g = headers.index("Grid Size") if "Grid Size" in hdr_set else -1
        h_b = headers.index("Block Size") if "Block Size" in hdr_set else -1
        units: list[str] = [""] * len(headers)
        data_start = 1
        if len(rows) >= 2 and not rows[1][h_k].strip():
            units = [u.strip() for u in rows[1]]
            data_start = 2
        meta_cols = {"ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context", "Stream", "Block Size", "Grid Size", "Device", "CC"}
        for r in rows[data_start:]:
            if len(r) <= h_k:
                continue
            kname = r[h_k].strip()
            if not kname:
                continue
            grid_s = r[h_g].strip() if (h_g >= 0 and h_g < len(r)) else ""
            blk_s = r[h_b].strip() if (h_b >= 0 and h_b < len(r)) else ""
            key = f"{kname} [{grid_s}x{blk_s}]" if (grid_s and blk_s) else kname
            display_name[key] = kname
            for ci, col_name in enumerate(headers):
                if col_name in meta_cols or ci >= len(r):
                    continue
                val = _safe_float(r[ci])
                if val is None:
                    continue
                unit = units[ci] if ci < len(units) else ""
                mname = _canonicalize_ncu_metric(col_name)
                val = _normalize_duration_us(mname, val, unit)
                target = samples_stalls if _is_stall_metric(mname) else samples_metrics
                target.setdefault(key, {}).setdefault(mname, []).append(val)

    # Emit median-aggregated kernel records (collapse to bare kernel name when unique)
    all_keys = sorted(set(samples_metrics) | set(samples_stalls))
    name_counts: dict[str, int] = {}
    for k in all_keys:
        bn = display_name.get(k, k)
        name_counts[bn] = name_counts.get(bn, 0) + 1

    kernels_out: list[dict[str, Any]] = []
    for k in all_keys:
        bn = display_name.get(k, k)
        label = bn if name_counts.get(bn, 0) == 1 else k
        m_agg = {m: round(statistics.median(vs), 6) for m, vs in samples_metrics.get(k, {}).items()}
        s_agg = {m: round(statistics.median(vs), 6) for m, vs in samples_stalls.get(k, {}).items()}
        kernels_out.append({"kernel": label, "metrics": m_agg, "stalls": s_agg, "line_hotspots": []})
    return {"kernels": kernels_out}


def extract_line_stalls(raw_source_csv_or_json: str, top_k: int = 10) -> dict[str, Any]:
    """Extract top per-source-line stall hotspots from NCU `--page source --csv` or JSON export."""
    text = raw_source_csv_or_json.strip()
    if not text:
        return {"total_samples": 0.0, "hotspots": []}
    if text.startswith("{") or text.startswith("["):
        try:
            data = json.loads(text)
            rows = data.get("hotspots", data) if isinstance(data, dict) else data
            rows = sorted(rows, key=lambda r: float(r.get("stall_samples", 0.0)), reverse=True)
            total = round(sum(float(r.get("stall_samples", 0.0)) for r in rows), 2)
            return {"total_samples": total, "hotspots": rows[:top_k]}
        except json.JSONDecodeError:
            pass

    clean_lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("==") and "," in ln]
    if len(clean_lines) < 2:
        return {"total_samples": 0.0, "hotspots": []}
    reader = csv.DictReader(io.StringIO("\n".join(clean_lines)))
    hotspots: list[dict[str, Any]] = []
    grand_total = 0.0
    for row in reader:
        src_line = (row.get("Source") or row.get("Address") or "").strip()
        line_no = (row.get("Line") or row.get("#") or "").strip()
        agg_total: float | None = None
        stall_cols: dict[str, float] = {}
        for k, v in row.items():
            if not k or not v or "stall" not in k.lower():
                continue
            val = _safe_float(v)
            if val is None:
                continue
            kl = k.lower()
            if any(m in kl for m in _STALL_AGG_MARKERS):
                if "all samples" in kl or "total" in kl:
                    agg_total = val
            else:
                stall_cols[k] = val
        line_samples = agg_total if agg_total is not None else sum(stall_cols.values())
        if line_samples <= 0:
            continue
        grand_total += line_samples
        dominant = max(stall_cols.items(), key=lambda kv: kv[1])[0] if stall_cols else "all_stalls"
        hotspots.append(
            {
                "line": line_no,
                "source": src_line[:140],
                "stall_samples": round(line_samples, 2),
                "dominant_stall": dominant,
                "breakdown": stall_cols,
            }
        )
    hotspots.sort(key=lambda h: h["stall_samples"], reverse=True)
    return {"total_samples": round(grand_total, 2), "hotspots": hotspots[:top_k]}


def load_ncu_metrics_path(path: Path) -> dict[str, Any]:
    """Load NCU metrics from CSV/JSON export OR directly from `.ncu-rep` via `ncu -i <path> --page raw --csv`."""
    if path.suffix.lower() in (".ncu-rep", ".ncu-repz"):
        proc = subprocess.run(
            ["ncu", "-i", str(path), "--page", "raw", "--csv"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to export `{path}` via `ncu -i ... --page raw --csv` (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return parse_ncu_metrics(proc.stdout)
    raw = path.read_bytes()
    if b"\x00" in raw[:1024]:
        raise ValueError(f"`{path}` appears to be binary; pass a `.ncu-rep`, `.csv`, or `.json` file.")
    return parse_ncu_metrics(raw.decode("utf-8", errors="replace"))


def load_ncu_source_stalls_path(path: Path, top_k: int = 10) -> dict[str, Any]:
    """Extract per-source-line stall hotspots from CSV/JSON export OR directly from `.ncu-rep`."""
    if path.suffix.lower() in (".ncu-rep", ".ncu-repz"):
        proc = subprocess.run(
            ["ncu", "-i", str(path), "--page", "source", "--csv"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to export source page from `{path}` via `ncu` (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return extract_line_stalls(proc.stdout, top_k=top_k)
    return extract_line_stalls(path.read_text(encoding="utf-8", errors="replace"), top_k=top_k)


def compare_ncu_reports(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Produce a concise A/B diff table across matching kernels, metrics, and top stalls."""
    base_map = {str(k["kernel"]): k for k in base.get("kernels", []) if "kernel" in k}
    cand_map = {str(k["kernel"]): k for k in cand.get("kernels", []) if "kernel" in k}
    rows: list[dict[str, Any]] = []
    for kname in sorted(set(base_map) | set(cand_map)):
        bm = base_map.get(kname, {}).get("metrics", {})
        cm = cand_map.get(kname, {}).get("metrics", {})
        b_dur = float(bm.get("gpu__time_duration.sum", bm.get("duration_us", 0.0)) or 0.0)
        c_dur = float(cm.get("gpu__time_duration.sum", cm.get("duration_us", 0.0)) or 0.0)
        delta_pct = ((b_dur - c_dur) / b_dur * 100.0) if b_dur > 0 else 0.0

        c_stalls = cand_map.get(kname, {}).get("stalls", {})
        top_stalls = sorted(
            [(s, float(v)) for s, v in c_stalls.items() if isinstance(v, (int, float))],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        rows.append(
            {
                "kernel": kname,
                "base_duration_us": round(b_dur, 3),
                "cand_duration_us": round(c_dur, 3),
                "speedup_pct": round(delta_pct, 2),
                "dram_sol_pct": cm.get(
                    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                    cm.get("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
                ),
                "compute_sol_pct": cm.get("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                "top_stalls": [{"metric": s, "value": round(v, 3)} for s, v in top_stalls],
                "line_hotspots": cand_map.get(kname, {}).get("line_hotspots", [])[:5],
            }
        )
    return {"comparisons": rows}


def render_ncu_compare_markdown(diff: dict[str, Any]) -> str:
    lines = [
        "# NCU A/B Comparison",
        "",
        "| Kernel | Base (us) | Cand (us) | Speedup | DRAM %SOL | SM %SOL | Top Stall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in diff.get("comparisons", []):
        st = r["top_stalls"][0]["metric"] if r["top_stalls"] else "-"
        dram = f"{r['dram_sol_pct']:.1f}%" if isinstance(r["dram_sol_pct"], (int, float)) else "-"
        sm = f"{r['compute_sol_pct']:.1f}%" if isinstance(r["compute_sol_pct"], (int, float)) else "-"
        lines.append(
            f"| `{r['kernel']}` | {r['base_duration_us']:.2f} | {r['cand_duration_us']:.2f} | "
            f"**{r['speedup_pct']:+.2f}%** | {dram} | {sm} | `{st}` |"
        )
    return "\n".join(lines) + "\n"


def summarize_nsys_stats(stats_json: dict[str, Any]) -> dict[str, Any]:
    """Summarize active GPU kernel vs memcpy vs exposed sync-bubble time."""
    step_ms = float(stats_json.get("step_wall_ms", 0.0))
    gpu_kernel_ms = float(stats_json.get("gpu_kernel_ms", 0.0))
    memcpy_ms = float(stats_json.get("memcpy_ms", 0.0))
    active_ms = float(stats_json.get("gpu_union_active_ms", gpu_kernel_ms + memcpy_ms))
    bubble_ms = max(0.0, step_ms - active_ms) if step_ms > 0 else 0.0
    bubble_pct = (bubble_ms / step_ms * 100.0) if step_ms > 0 else 0.0
    return {
        "step_wall_ms": round(step_ms, 4),
        "gpu_kernel_ms": round(gpu_kernel_ms, 4),
        "memcpy_ms": round(memcpy_ms, 4),
        "gpu_union_active_ms": round(active_ms, 4),
        "sync_bubble_ms": round(bubble_ms, 4),
        "sync_bubble_pct": round(bubble_pct, 2),
        "sync_bubble_alert": bubble_pct >= 10.0,
    }


def _parse_nsys_ns(row: dict[str, str]) -> float:
    for k, v in row.items():
        if not k or not v:
            continue
        kl = k.lower()
        if "total time" in kl:
            val = _safe_float(v)
            if val is None:
                continue
            if "(ns)" in kl or "(nsec)" in kl:
                return val
            if "(us)" in kl or "(usec)" in kl:
                return val * 1e3
            if "(ms)" in kl or "(msec)" in kl:
                return val * 1e6
            if "(s)" in kl or "(sec)" in kl:
                return val * 1e9
            return val
    return 0.0


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _merge_interval_union_ns(intervals: list[tuple[int, int]]) -> int:
    return sum(max(0, e - s) for s, e in _merge_intervals(intervals))


def _overlaps_any(s: int, e: int, windows: list[tuple[int, int]]) -> bool:
    return any(s < we and e > ws for ws, we in windows)


def _query_sqlite_nvtx_windows(
    con: sqlite3.Connection,
    tables: set[str],
    nvtx_range: str | None,
) -> list[tuple[int, int]] | None:
    """Return merged `[start, end]` NVTX windows when `nvtx_range` is requested & `NVTX_EVENTS` exists, else None."""
    if not nvtx_range or "NVTX_EVENTS" not in tables:
        return None
    cols = {r[1] for r in con.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()}
    has_text = "text" in cols
    has_text_id = "textId" in cols and "StringIds" in tables
    if has_text and has_text_id:
        rows = con.execute(
            "SELECT n.start, n.end FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId = s.id "
            "WHERE n.end > n.start AND (n.text = ? OR s.value = ?)",
            (nvtx_range, nvtx_range),
        ).fetchall()
    elif has_text:
        rows = con.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE end > start AND text = ?",
            (nvtx_range,),
        ).fetchall()
    elif has_text_id:
        rows = con.execute(
            "SELECT n.start, n.end FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId = s.id "
            "WHERE n.end > n.start AND s.value = ?",
            (nvtx_range,),
        ).fetchall()
    else:
        return None
    return _merge_intervals([(int(s), int(e)) for s, e in rows if int(e) > int(s)])


def _query_sqlite_union_active_ns(
    sqlite_path: Path,
    nvtx_range: str | None = None,
) -> tuple[int, int, int] | None:
    """Compute exact mathematical interval union across KERNEL/MEMCPY/MEMSET in an NSYS `.sqlite` DB."""
    if not sqlite_path.is_file():
        return None
    con = sqlite3.connect(str(sqlite_path))
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        nvtx_windows = _query_sqlite_nvtx_windows(con, tables, nvtx_range)
        if nvtx_windows is not None and not nvtx_windows:
            return 0, 0, 0
        intervals: list[tuple[int, int]] = []
        kern_ns = 0
        mem_ns = 0
        for tbl, is_kern in (
            ("CUPTI_ACTIVITY_KIND_KERNEL", True),
            ("CUPTI_ACTIVITY_KIND_MEMCPY", False),
            ("CUPTI_ACTIVITY_KIND_MEMSET", False),
        ):
            if tbl not in tables:
                continue
            for s, e in con.execute(f"SELECT start, end FROM {tbl} WHERE end > start").fetchall():
                si, ei = int(s), int(e)
                if nvtx_windows is not None and not _overlaps_any(si, ei, nvtx_windows):
                    continue
                intervals.append((si, ei))
                if is_kern:
                    kern_ns += ei - si
                else:
                    mem_ns += ei - si
        if not intervals:
            return (0, 0, 0) if nvtx_windows is not None else None
        return kern_ns, mem_ns, _merge_interval_union_ns(intervals)
    finally:
        con.close()


def _csv_rows_from_nsys_blob(blob: str) -> list[dict[str, str]]:
    lines = [ln for ln in blob.splitlines() if ln.strip() and "," in ln]
    # Skip leading informational lines before header row containing `Time` or `Total Time`
    start = 0
    for i, ln in enumerate(lines):
        if "Total Time" in ln or "Time (%)" in ln:
            start = i
            break
    if start >= len(lines) - 1:
        return []
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def parse_nsys_csv_summary(
    kern_csv: str = "",
    mem_csv: str = "",
    api_csv: str = "",
    step_wall_ms: float = 0.0,
    steps: int = 1,
    top_k: int = 10,
    exact_union_ms: float | None = None,
) -> dict[str, Any]:
    """Parse `nsys stats --format csv` (`cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, `cuda_api_sum`)."""
    n_steps = max(1, int(steps))
    kern_rows: list[tuple[str, float]] = []
    gpu_kernel_ns = 0.0
    for row in _csv_rows_from_nsys_blob(kern_csv):
        ns = _parse_nsys_ns(row)
        name = (row.get("Name") or row.get("Kernel Name") or "").strip()
        if ns > 0:
            gpu_kernel_ns += ns
            kern_rows.append((name, ns / 1e6 / n_steps))

    memcpy_ns = 0.0
    for row in _csv_rows_from_nsys_blob(mem_csv):
        memcpy_ns += _parse_nsys_ns(row)

    sync_api_calls: list[dict[str, Any]] = []
    for row in _csv_rows_from_nsys_blob(api_csv):
        name = (row.get("Name") or "").strip()
        if any(tok in name for tok in ("Synchronize", "Wait", "GraphLaunch", "LaunchHostFunc")):
            ns = _parse_nsys_ns(row)
            sync_api_calls.append({"name": name, "per_step_ms": round(ns / 1e6 / n_steps, 4)})

    gpu_kernel_ms = gpu_kernel_ns / 1e6 / n_steps
    memcpy_ms = memcpy_ns / 1e6 / n_steps
    approx_sum_ms = gpu_kernel_ms + memcpy_ms
    active_ms = exact_union_ms if exact_union_ms is not None else approx_sum_ms
    base = summarize_nsys_stats(
        {
            "step_wall_ms": step_wall_ms,
            "gpu_kernel_ms": gpu_kernel_ms,
            "memcpy_ms": memcpy_ms,
            "gpu_union_active_ms": active_ms,
        }
    )
    kern_rows.sort(key=lambda x: x[1], reverse=True)
    base["steps"] = n_steps
    base["exact_interval_union"] = exact_union_ms is not None
    if exact_union_ms is None and step_wall_ms > 0 and approx_sum_ms > step_wall_ms * 1.01:
        base["overlap_warning"] = (
            "CSV sum (kernel+memcpy) exceeds step_wall_ms due to concurrent streams; pass `.sqlite` for exact interval union."
        )
    base["top_kernels"] = [{"kernel": k, "per_step_ms": round(ms, 4)} for k, ms in kern_rows[:top_k]]
    base["sync_api"] = sorted(sync_api_calls, key=lambda x: x["per_step_ms"], reverse=True)[:top_k]
    return base


def _query_sqlite_top_kernels_ns(
    sqlite_path: Path,
    top_k: int = 10,
    nvtx_range: str | None = None,
) -> list[tuple[str, int]]:
    """Aggregate per-kernel total duration (ns) directly from an NSYS `.sqlite` DB."""
    if not sqlite_path.is_file():
        return []
    con = sqlite3.connect(str(sqlite_path))
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return []
        nvtx_windows = _query_sqlite_nvtx_windows(con, tables, nvtx_range)
        if nvtx_windows is not None and not nvtx_windows:
            return []
        cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()}
        name_col = "shortName" if "shortName" in cols else ("demangledName" if "demangledName" in cols else None)
        if name_col and "StringIds" in tables:
            if nvtx_windows is None:
                rows = con.execute(
                    f"SELECT s.value, SUM(k.end - k.start) AS dur FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                    f"LEFT JOIN StringIds s ON k.{name_col} = s.id WHERE k.end > k.start "
                    f"GROUP BY s.value ORDER BY dur DESC LIMIT ?",
                    (max(1, int(top_k)),),
                ).fetchall()
                return [(str(name or "<unknown>"), int(dur or 0)) for name, dur in rows if dur and dur > 0]
            totals: dict[str, int] = {}
            rows = con.execute(
                f"SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                f"LEFT JOIN StringIds s ON k.{name_col} = s.id WHERE k.end > k.start"
            ).fetchall()
            for name, s, e in rows:
                si, ei = int(s), int(e)
                if _overlaps_any(si, ei, nvtx_windows):
                    klabel = str(name or "<unknown>")
                    totals[klabel] = totals.get(klabel, 0) + (ei - si)
            ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
            return ranked[: max(1, int(top_k))]
        return []
    finally:
        con.close()


def summarize_nsys_rep_file(
    rep_path: Path,
    step_wall_ms: float = 0.0,
    steps: int = 1,
    top_k: int = 10,
    nvtx_range: str | None = None,
) -> dict[str, Any]:
    """Summarize `.sqlite` (exact interval union + per-kernel totals) or `.nsys-rep` via `nsys stats --format csv`."""
    exact_union_ms: float | None = None
    n_steps = max(1, int(steps))
    if rep_path.suffix.lower() == ".sqlite":
        u = _query_sqlite_union_active_ns(rep_path, nvtx_range=nvtx_range)
        if u is not None:
            exact_union_ms = u[2] / 1e6 / n_steps
            top_k_rows = _query_sqlite_top_kernels_ns(rep_path, top_k=top_k, nvtx_range=nvtx_range)
            out: dict[str, Any] = {
                **summarize_nsys_stats(
                    {
                        "step_wall_ms": step_wall_ms,
                        "gpu_kernel_ms": u[0] / 1e6 / n_steps,
                        "memcpy_ms": u[1] / 1e6 / n_steps,
                        "gpu_union_active_ms": exact_union_ms,
                    }
                ),
                "steps": n_steps,
                "exact_interval_union": True,
                "top_kernels": [{"kernel": k, "per_step_ms": round(ns / 1e6 / n_steps, 4)} for k, ns in top_k_rows],
                "sync_api": [],
            }
            if nvtx_range is not None:
                out["nvtx_range"] = nvtx_range
            return out

    reports = ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "cuda_api_sum")
    blobs: dict[str, str] = {}
    errors: list[str] = []
    for rep in reports:
        proc = subprocess.run(
            ["nsys", "stats", "--report", rep, "--format", "csv", str(rep_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )
        if proc.returncode == 0:
            blobs[rep] = proc.stdout
        else:
            errors.append(f"{rep}:rc={proc.returncode}:{proc.stderr.strip()[:120]}")
    if not blobs:
        raise RuntimeError(f"nsys stats failed on `{rep_path}`: {'; '.join(errors)}")
    return parse_nsys_csv_summary(
        kern_csv=blobs.get("cuda_gpu_kern_sum", ""),
        mem_csv=blobs.get("cuda_gpu_mem_time_sum", ""),
        api_csv=blobs.get("cuda_api_sum", ""),
        step_wall_ms=step_wall_ms,
        steps=steps,
        top_k=top_k,
        exact_union_ms=exact_union_ms,
    )
