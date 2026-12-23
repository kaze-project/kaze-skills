"""Speculative benchmark inputs and evidence for edge optimization campaigns."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib
from typing import Any

SPEC_OBJECTIVES = ("system", "algorithm")
_CALIBRATION_KEYS = frozenset({"mean_accept_length", "accept_length_probs", "acceptance_seed"})


@dataclass(frozen=True)
class EdgeScenario:
    phase: str
    mode: str | None
    width: int | None
    context: int
    seqs: int
    seed: int
    weight: float
    mean: float | None = None
    probabilities: tuple[float, ...] | None = None


def _number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_edge_workload(
    path: Path, *, spec_objective: str = "system", guard: bool = False,
) -> dict[str, EdgeScenario]:
    """Check landing inputs before taking the hardware lease. Raw verification is diagnostic."""
    if spec_objective not in SPEC_OBJECTIVES:
        raise ValueError(f"unknown speculative objective {spec_objective!r}")
    with path.open("rb") as f:
        scenarios = tomllib.load(f).get("scenarios")
    if not isinstance(scenarios, list) or not scenarios or not all(isinstance(s, dict) for s in scenarios):
        raise ValueError(f"{path} requires a non-empty [[scenarios]] array")
    expected: dict[str, EdgeScenario] = {}
    positive_natural = False
    for sc in scenarios:
        phase = sc.get("phase")
        name = sc.get("name")
        label = f"{path} {phase} scenario {name!r}"
        if not isinstance(name, str) or not name.strip() or name in expected:
            raise ValueError(f"{label} needs a unique non-empty name")
        if phase not in ("prefill", "decode", "spec_decode"):
            raise ValueError(f"{label} needs a valid phase")
        ids, prompt = sc.get("tokens"), sc.get("prompt")
        if "tokens" in sc and not isinstance(ids, list):
            if type(ids) is not int or ids < 1 or ids != sc.get("rows", ids):
                raise ValueError(f"{label} needs positive integer tokens matching rows or a list of token IDs")
        width = sc.get("rows", ids if type(ids) is int else None)
        if width is not None and (type(width) is not int or width < 1):
            raise ValueError(f"{label} requires positive rows")
        context, seqs = sc.get("context", (width or 1) if phase == "prefill" else 16), sc.get("seqs", 1)
        if type(context) is not int or context <= 0 or type(seqs) is not int or seqs <= 0:
            raise ValueError(f"{label} requires positive context and seqs")
        weight = sc.get("weight", 1)
        if not _number(weight) or weight < 0:
            raise ValueError(f"{label} needs a finite nonnegative weight")
        calibrated = bool(_CALIBRATION_KEYS.intersection(sc))
        if phase != "spec_decode":
            if calibrated or "acceptance" in sc:
                raise ValueError(f"{path} acceptance fields require spec_decode")
            if phase == "prefill":
                context = max(context, width or 1)
            expected[name] = EdgeScenario(phase, None, width or 1, context, seqs, 0, weight)
            continue
        mode = sc.get("acceptance", "natural")
        if mode == "raw_verify":
            raise ValueError(f"{label} raw_verify measures verification only and cannot qualify a performance gate")
        if mode not in ("forced", "natural"):
            raise ValueError(f"{label} unknown acceptance mode")
        if width is not None and not 1 < width <= context:
            raise ValueError(f"{label} requires 1 < rows <= context")
        seed = sc.get("acceptance_seed", 0)
        if mode == "forced":
            if spec_objective == "algorithm":
                raise ValueError(f"{label} changing the draft or acceptance algorithm requires natural acceptance")
            if isinstance(ids, list) or "prompt" in sc or "rows" not in sc:
                raise ValueError(f"{label} forced replay requires explicit rows without prompt IDs or text")
            if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
                raise ValueError(f"{label} acceptance_seed must be an unsigned 32-bit integer")
            if ("mean_accept_length" in sc) == ("accept_length_probs" in sc):
                raise ValueError(f"{label} needs exactly one of mean_accept_length or accept_length_probs")
            if "mean_accept_length" in sc:
                mean = sc["mean_accept_length"]
                if not _number(mean) or not 1 <= mean <= width:
                    raise ValueError(f"{label} mean_accept_length must lie within [1, rows]")
            else:
                probs = sc["accept_length_probs"]
                if (not isinstance(probs, list) or len(probs) != width
                        or any(not _number(p) or not 0 <= p <= 1 for p in probs)
                        or abs(math.fsum(probs) - 1.0) > 1e-6):
                    raise ValueError(f"{label} needs one probability per length 1..rows summing to 1")
        else:
            if calibrated:
                raise ValueError(f"{label} natural acceptance cannot set forced calibration or seed")
            if isinstance(ids, list):
                if prompt is not None or not ids or any(type(t) is not int or not 0 <= t <= 0xFFFFFFFF for t in ids):
                    raise ValueError(f"{label} requires unsigned token IDs without a second prompt")
                if width is not None and len(ids) < max(1, context - width):
                    raise ValueError(f"{label} needs at least {max(1, context - width)} real prompt tokens")
            elif not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{label} needs real tokens or prompt for natural acceptance")
            positive_natural |= weight > 0
        expected[name] = EdgeScenario(
            phase, mode, width, context, seqs, seed, weight, sc.get("mean_accept_length"),
            tuple(sc["accept_length_probs"]) if "accept_length_probs" in sc else None,
        )
    if not any(sc.weight > 0 for sc in expected.values()):
        raise ValueError(f"{path} needs a positive-weight scenario")
    if spec_objective == "algorithm" and not guard and not positive_natural:
        raise ValueError(f"{path} needs a positive-weight natural spec_decode scenario for algorithm comparisons")
    return expected


def check_edge_report(
    payload: dict[str, Any], expected: dict[str, EdgeScenario], guard_limit: float | None = None,
) -> str | None:
    """Bind both sides to the pinned workload and check each weighted guard independently."""
    rows = payload.get("scenarios")
    if not isinstance(rows, list):
        return "missing_edge_scenarios"
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            return "invalid_scenario_report"
        name = row["name"]
        sc = expected.get(name)
        if sc is None or name in seen:
            return f"unexpected_scenario:{name}"
        seen.add(name)
        if (row.get("phase") != sc.phase or not _number(row.get("weight")) or row["weight"] != sc.weight
                or type(row.get("context")) is not int or row["context"] != sc.context
                or type(row.get("seqs")) is not int or row["seqs"] != sc.seqs
                or type(row.get("rows")) is not int or row["rows"] < 1
                or (sc.width is not None and row["rows"] != sc.width)):
            return f"wrong_scenario_geometry:{name}"
        if guard_limit is not None and sc.weight > 0:
            delta = row.get("delta_pct")
            if not _number(delta):
                return f"invalid_guard_delta:{name}"
            if delta < -guard_limit:
                return f"guard_scenario_regressed:{name}:{delta:.2f}%"
        if sc.phase != "spec_decode":
            continue
        if row.get("acceptance") != sc.mode or row.get("synthetic_verify", False) is not False:
            return f"wrong_acceptance:{name}"
        width = row.get("rows")
        if width < 2 or width > sc.context:
            return f"wrong_speculative_geometry:{name}"
        forced = sc.mode == "forced"
        if forced:
            if (type(row.get("acceptance_seed")) is not int or row["acceptance_seed"] != sc.seed
                    or row.get("timing_scope") != "draft_verify"):
                return f"wrong_forced_controls:{name}"
            if sc.mean is not None:
                if ("accept_length_probs" in row or not _number(row.get("mean_accept_length"))
                        or row["mean_accept_length"] != sc.mean):
                    return f"wrong_forced_calibration:{name}"
            else:
                probs = row.get("accept_length_probs")
                if ("mean_accept_length" in row or not isinstance(probs, list)
                        or not all(_number(p) for p in probs) or tuple(probs) != sc.probabilities):
                    return f"wrong_forced_calibration:{name}"
        elif _CALIBRATION_KEYS.intersection(row):
            return f"unexpected_forced_controls:{name}"
        for side in ("ref", "cand"):
            if row.get(f"{side}_acceptance") != sc.mode:
                return f"wrong_{side}_acceptance:{name}"
            mean = row.get(f"{side}_mean_forced_tokens" if forced else f"{side}_mean_accepted_tokens")
            rate = row.get(f"{side}_simulated_tok_s" if forced else f"{side}_effective_tok_s")
            verify = row.get(f"{side}_verify_tok_s")
            forbidden = ("mean_accepted_tokens", "effective_tok_s") if forced else ("mean_forced_tokens", "simulated_tok_s")
            if (any(f"{side}_{key}" in row for key in forbidden)
                    or not _number(mean) or not 1 <= mean <= width or not _number(rate) or rate <= 0
                    or not _number(verify) or verify <= 0 or rate > verify
                    or not _number(row.get(f"{side}_tok_s")) or row[f"{side}_tok_s"] != rate):
                return f"invalid_{side}_acceptance_metrics:{name}"
            # The runtime rounds rates to two decimals and the realized mean to three.
            if abs(rate - verify * (mean / width)) > 0.010001 + verify * (0.000501 / width):
                return f"inconsistent_{side}_acceptance_rate:{name}"
        if forced and row["ref_mean_forced_tokens"] != row["cand_mean_forced_tokens"]:
            return f"different_forced_counts:{name}"
    missing = sorted(set(expected) - seen)
    return f"missing_edge_scenario:{missing[0]}" if missing else None
