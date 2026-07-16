"""Cold-start heuristic used until the first trained artifact exists.

It is deliberately simple and rank-sane: bot-like chunks (regular bet sizing,
high call/check discipline, deep street play, low action entropy) score above
0.5; human-like chunks score below. Once training has produced an artifact the
runtime ignores this path entirely.
"""

from __future__ import annotations

from typing import Any, Dict, List

from poker44.detector import primitives as P


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def heuristic_chunk_score(chunk: List[Dict[str, Any]]) -> float:
    if not chunk:
        return 0.5

    reg = P.sizing_regularity(chunk)
    mat = P.per_hand_matrix(chunk)

    def m(name: str) -> float:
        vals = mat.get(name, [0.0])
        return sum(vals) / len(vals) if vals else 0.0

    call = m("r_call")
    check = m("r_check")
    fold = m("r_fold")
    raise_ = m("r_raise")
    streets = m("n_streets")
    entropy_ = m("action_entropy")

    # Regularity: fewer distinct sizes / high mode share => bot-like.
    regularity_signal = _clamp01(reg["reg_mode_share"]) * 0.5 + _clamp01(1.0 - reg["reg_distinct_ratio"]) * 0.5

    score = 0.5
    score += 0.20 * (regularity_signal - 0.5) * 2.0
    score += 0.16 * _clamp01(call / 0.35 - 0.5)
    score += 0.10 * _clamp01(check / 0.30 - 0.5)
    score += 0.10 * _clamp01((streets - 1.5) / 2.5)
    score -= 0.14 * _clamp01(fold / 0.55 - 0.5)
    score -= 0.08 * _clamp01(raise_ / 0.25 - 0.5)
    score -= 0.10 * _clamp01(entropy_ / 2.0 - 0.5)
    return round(_clamp01(score), 6)
