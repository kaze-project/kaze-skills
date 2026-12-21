"""Single-source Agent Roofline trace analyzer, multi-harness transcript parser & web exporter.

Parses real on-disk session JSONLs across:
  - Antigravity CLI (`agy`): `transcript.jsonl`
  - Claude Code (`claude`): `~/.claude/projects/<slug>/*.jsonl`
  - OpenAI Codex CLI (`codex`): `rollout-*.jsonl`
plus deterministic `.kaze/*/events.jsonl`, computing the 6 Agent Roofline Redline Metrics:
  1. Active Coding Ratio
  2. Lock Wait %            (alert > 20%)
  3. Reject Land Time %     (alert > 15%)
  4. Cache-Bust Tax %       (alert > 15%, post-warmup cache_read == 0 & input > 10K)
  5. Compaction Count       (alert > 5)
  6. P99 Turn Output / Latency
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
import re
from typing import Any

REDLINES = {
    "lock_wait_pct": 20.0,
    "reject_land_pct": 15.0,
    "cache_bust_tax_pct": 15.0,
    "compaction_count": 5,
}

PLACEHOLDER_RE = re.compile(r"<[a-zA-Z0-9_\- ]{2,40}>|\bTODO\b|\bTBD\b")

REQUIRED_DELIVERABLES: dict[str, tuple[str, ...]] = {
    "bringup": ("report.md", "pitfalls.md", "trace.md", "trace.json"),
    "optimize": ("report.md", "pitfalls.md", "trace.md", "trace.json"),
    "explore": ("report.md", "pareto.md", "pitfalls.md", "trace.md", "trace.json"),
    "integrate": ("report.md", "pitfalls.md", "trace.md", "trace.json"),
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(math.ceil((pct / 100.0) * len(xs))) - 1))
    return xs[idx]


def _parse_ts_epoch(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str) and val.strip():
        try:
            return dt.datetime.fromisoformat(val.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def parse_harness_transcript(jsonl_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse an `agy`, `claude`, or `codex` JSONL transcript into normalized `(turns, tools)`."""
    turns: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    tools_by_id: dict[str, dict[str, Any]] = {}
    seen_msg_ids: set[str] = set()
    prev_ts: float | None = None

    if not jsonl_path.is_file():
        return turns, tools

    for raw in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        cur_ts = _parse_ts_epoch(obj.get("timestamp") or obj.get("ts"))
        inferred_dur = 0.0
        if cur_ts is not None and prev_ts is not None and cur_ts >= prev_ts:
            inferred_dur = min(3600.0, cur_ts - prev_ts)
        if cur_ts is not None:
            prev_ts = cur_ts

        ev_type = str(obj.get("type", obj.get("event", ""))).lower()
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else None
        payload_type = str(payload.get("type", "")).lower() if payload else ""

        # Deduplicate repeated Claude streaming assistant messages sharing the same `message.id`
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else None
        msg_id = str(msg.get("id", "")) if msg else ""

        usage = obj.get("usage")
        is_anthropic_usage = False
        if not isinstance(usage, dict) and msg is not None:
            usage = msg.get("usage")
            is_anthropic_usage = isinstance(usage, dict)
        if not isinstance(usage, dict) and payload is not None:
            payload_info = payload.get("info")
            if isinstance(payload_info, dict) and isinstance(payload_info.get("last_token_usage"), dict):
                usage = payload_info.get("last_token_usage")
            elif isinstance(payload.get("usage"), dict):
                usage = payload.get("usage")

        is_compact = bool(
            obj.get("is_compaction")
            or "compact" in ev_type
            or "summary" in ev_type
            or "compact" in payload_type
        )

        if isinstance(usage, dict) and not (msg_id and msg_id in seen_msg_ids):
            if msg_id:
                seen_msg_ids.add(msg_id)
            cache_read = int(
                usage.get("cache_read_input_tokens")
                or usage.get("cache_read")
                or usage.get("cached_tokens")
                or usage.get("cached_input_tokens")
                or 0
            )
            if "uncached_input" in usage:
                uncached = int(usage["uncached_input"] or 0)
            elif is_anthropic_usage or "cache_creation_input_tokens" in usage or "cache_read_input_tokens" in usage:
                # Anthropic API `input_tokens` is ALREADY the uncached portion; never subtract `cache_read`!
                uncached = int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
            else:
                inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                uncached = max(0, inp - cache_read)
            output = int(
                usage.get("output_tokens") or usage.get("completion_tokens") or usage.get("output") or 0
            )
            dur = float(obj.get("duration_s", 0.0) or 0.0) or inferred_dur
            turns.append(
                {
                    "uncached_input": uncached,
                    "cache_read": cache_read,
                    "output": output,
                    "duration_s": round(dur, 4),
                    "is_compaction": is_compact,
                }
            )
        elif is_compact:
            turns.append(
                {"uncached_input": 0, "cache_read": 0, "output": 0, "duration_s": 0.0, "is_compaction": True}
            )

        # 2. Top-level AGY / Codex tool records
        if ev_type in ("tool_result", "tool_call", "command", "function_call_output") or "tool_name" in obj:
            tname = str(obj.get("tool_name", obj.get("tool", obj.get("name", "tool"))))
            rc = obj.get("exit_code", obj.get("returncode"))
            failed = bool(obj.get("failed") or obj.get("is_error") or (isinstance(rc, int) and rc != 0))
            cat = str(obj.get("category", "edit" if any(k in tname.lower() for k in ("edit", "write", "patch")) else "shell"))
            rec = {
                "tool_name": tname,
                "category": cat,
                "duration_s": float(obj.get("duration_s", 0.0) or 0.0),
                "gpu_lock_wait_s": float(obj.get("gpu_lock_wait_s", 0.0) or 0.0),
                "failed": failed,
            }
            tools.append(rec)
            cid = str(obj.get("call_id") or obj.get("tool_use_id") or "")
            if cid:
                tools_by_id[cid] = rec

        # 3. Claude nested `message.content` `tool_use` / `tool_result` blocks (correlated by `tool_use_id`)
        msg_content = msg.get("content") if msg else None
        if isinstance(msg_content, list):
            for block in msg_content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type", "")).lower()
                if btype == "tool_use":
                    tname = str(block.get("name", "tool"))
                    cat = "edit" if any(k in tname.lower() for k in ("edit", "write", "patch")) else "shell"
                    rec = {
                        "tool_name": tname,
                        "category": cat,
                        "duration_s": 0.0,
                        "gpu_lock_wait_s": 0.0,
                        "failed": False,
                        "call_id": str(block.get("id") or ""),
                    }
                    tools.append(rec)
                    bid = str(block.get("id") or "")
                    if bid:
                        tools_by_id[bid] = rec
                elif btype == "tool_result" and block.get("is_error"):
                    tid = str(block.get("tool_use_id") or "")
                    if tid and tid in tools_by_id:
                        tools_by_id[tid]["failed"] = True
                    elif tools:
                        tools[-1]["failed"] = True

        # 4. Codex `response_item` nested function/tool call & output records (correlated by `call_id`)
        if ev_type == "response_item" and payload is not None:
            if payload_type in ("function_call", "custom_tool_call"):
                tname = str(payload.get("name", "tool"))
                cat = "edit" if any(k in tname.lower() for k in ("edit", "write", "patch")) else "shell"
                rec = {
                    "tool_name": tname,
                    "category": cat,
                    "duration_s": float(payload.get("duration_s", 0.0) or 0.0),
                    "gpu_lock_wait_s": float(payload.get("gpu_lock_wait_s", 0.0) or 0.0),
                    "failed": False,
                    "call_id": str(payload.get("call_id") or ""),
                }
                tools.append(rec)
                cid = str(payload.get("call_id") or "")
                if cid:
                    tools_by_id[cid] = rec
            elif payload_type in ("function_call_output", "custom_tool_call_output"):
                raw_out = str(payload.get("output", ""))
                rc_m = re.search(r"Process exited with code (\d+)", raw_out)
                failed = bool(payload.get("is_error")) or (rc_m is not None and int(rc_m.group(1)) != 0)
                if failed:
                    cid = str(payload.get("call_id") or "")
                    if cid and cid in tools_by_id:
                        tools_by_id[cid]["failed"] = True
                    elif tools:
                        tools[-1]["failed"] = True

    return turns, tools


def analyze_trace_records(
    turns: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    events: list[dict[str, Any]],
    mode: str = "optimize",
) -> dict[str, Any]:
    """Compute Agent Roofline 6 metrics + redline alerts from normalized records."""
    total_uncached = sum(int(t.get("uncached_input", 0)) for t in turns)
    total_cache_read = sum(int(t.get("cache_read", 0)) for t in turns)
    total_output = sum(int(t.get("output", 0)) for t in turns)
    compactions = sum(1 for t in turns if t.get("is_compaction"))

    # Skip the first real usage turn when it is a cold-start warmup (`cr == 0`), even if preceded by
    # a non-usage compaction marker. Afterwards, count a turn as a cache bust whenever large uncached
    # input dominates (>50% of that turn's input tokens).
    seen_first_usage = False
    cache_bust_tokens = 0
    for t in turns:
        cr = int(t.get("cache_read", 0))
        ui = int(t.get("uncached_input", 0))
        if ui == 0 and cr == 0:
            continue
        if not seen_first_usage:
            seen_first_usage = True
            if cr == 0:
                continue
        if ui > 10_000 and ui > cr:
            cache_bust_tokens += ui

    cache_bust_tax_pct = (cache_bust_tokens / total_uncached * 100.0) if total_uncached > 0 else 0.0
    cache_hit_pct = (
        total_cache_read / (total_cache_read + total_uncached) * 100.0
        if (total_cache_read + total_uncached) > 0
        else 100.0
    )

    total_tool_s = sum(float(t.get("duration_s", 0.0)) for t in tools)
    lock_wait_s = sum(float(t.get("gpu_lock_wait_s", 0.0)) for t in tools)
    failed_tools = sum(1 for t in tools if t.get("failed"))
    coding_s = sum(
        float(t.get("duration_s", 0.0))
        for t in tools
        if t.get("category") in ("edit", "build", "unit_test", "profile", "llm_think")
    )
    turn_s = sum(float(t.get("duration_s", 0.0)) for t in turns)
    # Include `lock_wait_s` in total denominator so `lock_wait_pct` stays strictly in [0, 100] even if tool `duration_s == 0`
    active_s = max(total_tool_s + turn_s, lock_wait_s)

    land_pass_s = sum(float(e.get("duration_s", 0.0)) for e in events if e.get("event") == "land_pass")
    land_reject_s = sum(float(e.get("duration_s", 0.0)) for e in events if e.get("event") == "land_reject")
    land_total_s = land_pass_s + land_reject_s
    land_pass_n = sum(1 for e in events if e.get("event") == "land_pass")
    land_reject_n = sum(1 for e in events if e.get("event") == "land_reject")

    active_coding_ratio_pct = ((coding_s + turn_s) / active_s) * 100.0 if active_s > 0 else 0.0
    lock_wait_pct = min(100.0, (lock_wait_s / active_s) * 100.0) if active_s > 0 else 0.0
    reject_land_pct = (land_reject_s / land_total_s) * 100.0 if land_total_s > 0 else 0.0
    p99_turn_output = int(_percentile([float(t.get("output", 0)) for t in turns], 99.0))
    p99_turn_s = round(_percentile([float(t.get("duration_s", 0.0)) for t in turns], 99.0), 2)

    alerts: list[str] = []
    if lock_wait_pct > REDLINES["lock_wait_pct"]:
        alerts.append(f"LOCK_WAIT_HIGH: {lock_wait_pct:.1f}% > {REDLINES['lock_wait_pct']:.0f}%")
    if reject_land_pct > REDLINES["reject_land_pct"]:
        alerts.append(f"REJECT_LAND_HIGH: {reject_land_pct:.1f}% > {REDLINES['reject_land_pct']:.0f}%")
    if cache_bust_tax_pct > REDLINES["cache_bust_tax_pct"]:
        alerts.append(f"CACHE_BUST_HIGH: {cache_bust_tax_pct:.1f}% > {REDLINES['cache_bust_tax_pct']:.0f}%")
    if compactions > REDLINES["compaction_count"]:
        alerts.append(f"COMPACTIONS_HIGH: {compactions} > {REDLINES['compaction_count']}")

    return {
        "mode": mode,
        "turns": len(turns),
        "tools": len(tools),
        "failed_tools": failed_tools,
        "fail_rate_pct": round((failed_tools / len(tools) * 100.0) if tools else 0.0, 2),
        "tokens": {
            "uncached_input": total_uncached,
            "cache_read": total_cache_read,
            "output": total_output,
            "non_cached_total": total_uncached + total_output,
            "cache_hit_pct": round(cache_hit_pct, 2),
            "cache_bust_tokens": cache_bust_tokens,
        },
        "landing": {
            "passed": land_pass_n,
            "rejected": land_reject_n,
            "pass_s": round(land_pass_s, 2),
            "reject_s": round(land_reject_s, 2),
        },
        "agent_roofline": {
            "active_coding_ratio_pct": round(active_coding_ratio_pct, 2),
            "lock_wait_pct": round(lock_wait_pct, 2),
            "reject_land_pct": round(reject_land_pct, 2),
            "cache_bust_tax_pct": round(cache_bust_tax_pct, 2),
            "compaction_count": compactions,
            "p99_turn_output": p99_turn_output,
            "p99_turn_s": p99_turn_s,
        },
        "alerts": alerts,
    }


def render_trace_markdown(summary: dict[str, Any]) -> str:
    ar = summary["agent_roofline"]
    tk = summary["tokens"]
    ld = summary["landing"]
    lines = [
        f"# Agent Roofline Trace Audit (`{summary['mode']}`)",
        "",
        "## Agent Roofline 6-Metric Scorecard",
        "",
        "| Metric | Value | Redline | Status |",
        "| --- | ---: | ---: | --- |",
        f"| Active Coding Ratio | {ar['active_coding_ratio_pct']:.1f}% | — | OK |",
        f"| Lock Wait % | {ar['lock_wait_pct']:.1f}% | <= {REDLINES['lock_wait_pct']:.0f}% | {'ALERT' if ar['lock_wait_pct'] > REDLINES['lock_wait_pct'] else 'OK'} |",
        f"| Reject Land Time % | {ar['reject_land_pct']:.1f}% | <= {REDLINES['reject_land_pct']:.0f}% | {'ALERT' if ar['reject_land_pct'] > REDLINES['reject_land_pct'] else 'OK'} |",
        f"| Cache-Bust Tax % | {ar['cache_bust_tax_pct']:.1f}% | <= {REDLINES['cache_bust_tax_pct']:.0f}% | {'ALERT' if ar['cache_bust_tax_pct'] > REDLINES['cache_bust_tax_pct'] else 'OK'} |",
        f"| Compaction Count | {ar['compaction_count']} | <= {REDLINES['compaction_count']} | {'ALERT' if ar['compaction_count'] > REDLINES['compaction_count'] else 'OK'} |",
        f"| P99 Turn Output / Latency | {ar['p99_turn_output']} tok / {ar['p99_turn_s']}s | — | INFO |",
        "",
        "## Token & Landing Totals",
        "",
        f"- **Turns / Tools (Fail%)**: `{summary['turns']}` / `{summary['tools']}` (`{summary['fail_rate_pct']:.1f}%`)",
        f"- **Non-Cached Tokens**: `{tk['non_cached_total']:,}` (uncached in `{tk['uncached_input']:,}` + out `{tk['output']:,}`; cache hit `{tk['cache_hit_pct']:.2f}%`)",
        f"- **Landings**: `{ld['passed']}` passed (`{ld['pass_s']:.1f}s`) / `{ld['rejected']}` rejected (`{ld['reject_s']:.1f}s`)",
    ]
    if summary["alerts"]:
        lines += ["", "## Redline Alerts", ""] + [f"- **{a}**" for a in summary["alerts"]]
    return "\n".join(lines) + "\n"


def export_web_trace(
    summary: dict[str, Any],
    events: list[dict[str, Any]],
    baseline_value: float = 0.0,
    final_value: float = 0.0,
    metric_label: str = "serve.toml",
    metric_unit: str = "tok/s",
    direction: str = "up",
) -> dict[str, Any]:
    """Export web-visualization chart JSON directly from deterministic trace telemetry."""
    tk = summary["tokens"]
    ld = summary["landing"]
    ar = summary["agent_roofline"]
    landed = [e for e in events if e.get("event") == "land_pass"]
    sparkline = [0.0]
    if landed:
        deltas = [e.get("delta_pct") for e in landed]
        if all(isinstance(d, (int, float)) for d in deltas):
            cum = [1.0]
            for d in deltas:
                cum.append(cum[-1] * (1.0 + float(d) / 100.0))
            span = cum[-1] - cum[0]
            if abs(span) > 1e-9:
                sparkline = [round((v - cum[0]) / span, 3) for v in cum]
            else:
                sparkline = [0.0] + [round(i / len(landed), 3) for i in range(1, len(landed) + 1)]
        else:
            for i in range(1, len(landed) + 1):
                sparkline.append(round(i / len(landed), 3))
    else:
        sparkline.append(1.0)

    return {
        "track": summary["mode"],
        "metricLabel": metric_label,
        "metricUnit": metric_unit,
        "direction": direction,
        "baselineValue": baseline_value,
        "finalValue": final_value,
        "sparkline": sparkline,
        "efficiency": {
            "rejectedCount": ld["rejected"],
            "nonCachedM": round(tk["non_cached_total"] / 1e6, 2),
            "compactions": ar["compaction_count"],
            "cacheBustTaxPct": ar["cache_bust_tax_pct"],
            "lockWaitPct": ar["lock_wait_pct"],
            "telemetry": {
                "turns": summary["turns"],
                "rawToolCalls": summary["tools"],
                "failedTools": summary["failed_tools"],
                "uncachedInputM": round(tk["uncached_input"] / 1e6, 2),
                "cacheReadM": round(tk["cache_read"] / 1e6, 2),
                "outputM": round(tk["output"] / 1e6, 2),
            },
        },
        "alerts": summary["alerts"],
    }


def check_deliverables(target_dir: Path, mode: str) -> dict[str, Any]:
    """Machine-verify closing docs are present, non-empty, and placeholder-free."""
    required = REQUIRED_DELIVERABLES.get(mode, ("report.md", "pitfalls.md", "trace.md", "trace.json"))
    missing: list[str] = []
    empty: list[str] = []
    placeholders: dict[str, list[str]] = {}

    for fname in required:
        p = target_dir / fname
        if not p.is_file():
            missing.append(fname)
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if fname.endswith(".json"):
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, dict) or not parsed:
                    empty.append(fname)
            except json.JSONDecodeError:
                empty.append(fname)
            continue
        if len(text.strip()) < 40:
            empty.append(fname)
        cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        cleaned = re.sub(r"`[^`]+`", "", cleaned)
        hits = PLACEHOLDER_RE.findall(cleaned)
        if hits:
            placeholders[fname] = sorted(set(hits))[:10]

    ok = not missing and not empty and not placeholders
    return {
        "pass": ok,
        "dir": str(target_dir),
        "mode": mode,
        "missing": missing,
        "empty": empty,
        "placeholders": placeholders,
    }
