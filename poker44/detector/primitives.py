"""Low-level, dependency-light feature primitives over miner-visible hands.

Every function here tolerates missing keys and empty arrays, because the
validator's miner-visible projection (``poker44/validator/payload_view.py``)
strips hole cards, board cards, outcomes and blind/ante actions, and samples
only a window of actions. Primitives therefore only rely on fields that survive
that projection: action types, normalized bet sizes, pot geometry, street
labels and (bb-normalized) starting stacks.

These are shared building blocks. Each miner composes a *distinct* subset /
transform of them in its own ``features.py`` — that composition plus the
estimator in ``model.py`` is what makes every one of the sibling miners a
genuinely different model.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

ACTION_TYPES: tuple[str, ...] = ("fold", "check", "call", "bet", "raise")
STREETS: tuple[str, ...] = ("preflop", "flop", "turn", "river")


# --------------------------------------------------------------------------- #
# Safe accessors
# --------------------------------------------------------------------------- #
def as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def actions_of(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    acts = hand.get("actions")
    return [a for a in acts if isinstance(a, dict)] if isinstance(acts, list) else []


def players_of(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    ps = hand.get("players")
    return [p for p in ps if isinstance(p, dict)] if isinstance(ps, list) else []


def streets_of(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    ss = hand.get("streets")
    return [s for s in ss if isinstance(s, dict)] if isinstance(ss, list) else []


def action_type(action: Dict[str, Any]) -> str:
    return str(action.get("action_type", "") or "").strip().lower()


def sizing_bb(action: Dict[str, Any]) -> float:
    return as_float(action.get("normalized_amount_bb", 0.0))


# --------------------------------------------------------------------------- #
# Per-hand signals
# --------------------------------------------------------------------------- #
def action_type_counts(hand: Dict[str, Any]) -> Counter:
    return Counter(action_type(a) for a in actions_of(hand))


def action_type_ratios(hand: Dict[str, Any]) -> Dict[str, float]:
    counts = action_type_counts(hand)
    total = sum(counts.get(t, 0) for t in ACTION_TYPES)
    total = max(1, total)
    return {t: counts.get(t, 0) / total for t in ACTION_TYPES}


def aggression_factor(hand: Dict[str, Any]) -> float:
    """(bet + raise) / (call + check + fold), bounded."""
    c = action_type_counts(hand)
    aggressive = c.get("bet", 0) + c.get("raise", 0)
    passive = c.get("call", 0) + c.get("check", 0) + c.get("fold", 0)
    return aggressive / passive if passive else float(aggressive)


def positive_sizings(hand: Dict[str, Any]) -> List[float]:
    return [s for s in (sizing_bb(a) for a in actions_of(hand)) if s > 0.0]


def bet_to_pot_ratios(hand: Dict[str, Any]) -> List[float]:
    out: List[float] = []
    for a in actions_of(hand):
        amt = sizing_bb(a)
        pot_before = as_float(a.get("pot_before"))
        # pot_before is expressed in the visible currency, sizing in bb; use the
        # ratio of the action's own money movement to the pot growth instead.
        pot_after = as_float(a.get("pot_after"))
        growth = pot_after - pot_before
        if amt > 0 and growth > 0:
            out.append(min(10.0, growth / max(pot_before, 1e-6)))
    return out


def pot_growth_factors(hand: Dict[str, Any]) -> List[float]:
    out: List[float] = []
    for a in actions_of(hand):
        pb = as_float(a.get("pot_before"))
        pa = as_float(a.get("pot_after"))
        if pb > 0 and pa >= pb:
            out.append(min(10.0, pa / pb))
    return out


def streets_reached(hand: Dict[str, Any]) -> int:
    labels = {str(a.get("street", "")).lower() for a in actions_of(hand)}
    labels |= {str(s.get("street", "")).lower() for s in streets_of(hand)}
    return sum(1 for st in STREETS if st in labels)


def starting_stacks_bb(hand: Dict[str, Any]) -> List[float]:
    bb = as_float(hand.get("metadata", {}).get("bb", 0.0)) if isinstance(hand.get("metadata"), dict) else 0.0
    out: List[float] = []
    for p in players_of(hand):
        stack = as_float(p.get("starting_stack"))
        if bb > 0:
            out.append(stack / bb)
        elif stack > 0:
            out.append(stack)
    return out


def action_bigrams(hand: Dict[str, Any]) -> Counter:
    seq = [action_type(a) for a in actions_of(hand) if action_type(a) in ACTION_TYPES]
    return Counter(zip(seq, seq[1:]))


def entropy(counts: Iterable[float]) -> float:
    vals = [c for c in counts if c > 0]
    total = sum(vals)
    if total <= 0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in vals)


def hand_signals(hand: Dict[str, Any]) -> Dict[str, float]:
    """A compact, model-agnostic per-hand signal vector."""
    ratios = action_type_ratios(hand)
    sizes = positive_sizings(hand)
    counts = action_type_counts(hand)
    n_actions = sum(counts.values())
    sig: Dict[str, float] = {
        "r_fold": ratios["fold"],
        "r_check": ratios["check"],
        "r_call": ratios["call"],
        "r_bet": ratios["bet"],
        "r_raise": ratios["raise"],
        "aggression": min(5.0, aggression_factor(hand)),
        "n_actions": float(n_actions),
        "n_streets": float(streets_reached(hand)),
        "n_players": float(len(players_of(hand))),
        "size_mean": _mean(sizes),
        "size_std": _std(sizes),
        "size_max": max(sizes) if sizes else 0.0,
        "size_min": min(sizes) if sizes else 0.0,
        "size_cv": (_std(sizes) / _mean(sizes)) if sizes and _mean(sizes) > 0 else 0.0,
        "n_distinct_sizes": float(len({round(s, 1) for s in sizes})),
        "action_entropy": entropy(counts.values()),
        "pot_growth_mean": _mean(pot_growth_factors(hand)),
        "stack_mean_bb": _mean(starting_stacks_bb(hand)),
        "stack_std_bb": _std(starting_stacks_bb(hand)),
    }
    return sig


# --------------------------------------------------------------------------- #
# Aggregation helpers (chunk = list of hands)
# --------------------------------------------------------------------------- #
def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _quantile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def aggregate(values: Sequence[float], *, prefix: str, stats=("mean", "std")) -> Dict[str, float]:
    """Summarize a per-hand signal across the hands of a chunk."""
    out: Dict[str, float] = {}
    for stat in stats:
        if stat == "mean":
            out[f"{prefix}_mean"] = _mean(values)
        elif stat == "std":
            out[f"{prefix}_std"] = _std(values)
        elif stat == "min":
            out[f"{prefix}_min"] = min(values) if values else 0.0
        elif stat == "max":
            out[f"{prefix}_max"] = max(values) if values else 0.0
        elif stat == "median":
            out[f"{prefix}_med"] = _quantile(values, 0.5)
        elif stat == "q10":
            out[f"{prefix}_q10"] = _quantile(values, 0.10)
        elif stat == "q90":
            out[f"{prefix}_q90"] = _quantile(values, 0.90)
        elif stat == "iqr":
            out[f"{prefix}_iqr"] = _quantile(values, 0.75) - _quantile(values, 0.25)
    return out


def chunk_all_sizings(chunk: Sequence[Dict[str, Any]]) -> List[float]:
    out: List[float] = []
    for hand in chunk:
        out.extend(positive_sizings(hand))
    return out


def sizing_regularity(chunk: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Bots tend to reuse a small set of bet sizes; humans spread them out."""
    sizes = chunk_all_sizings(chunk)
    if not sizes:
        return {"reg_std": 0.0, "reg_distinct_ratio": 0.0, "reg_mode_share": 0.0, "reg_entropy": 0.0}
    rounded = [round(s, 1) for s in sizes]
    counts = Counter(rounded)
    mode_share = max(counts.values()) / len(rounded)
    return {
        "reg_std": _std(sizes),
        "reg_distinct_ratio": len(counts) / len(rounded),
        "reg_mode_share": mode_share,
        "reg_entropy": entropy(counts.values()),
    }


def per_hand_matrix(chunk: Sequence[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Return {signal_name: [value per hand]} for a chunk."""
    rows = [hand_signals(h) for h in chunk] or [hand_signals({})]
    keys = list(rows[0].keys())
    return {k: [r.get(k, 0.0) for r in rows] for k in keys}
