"""Feature composition for miner #18 — tempo + stack view.

Distinct model identity: instead of a broad behavioral-ratio summary, this miner
looks at the *tempo* of a session (how many actions and streets each hand runs,
how the pot accelerates, the passive/aggressive rhythm captured by action
bigrams) together with a *stack pressure* view (per-hand and chunk-level starting
stacks in big blinds and their dispersion). Automated agents tend to play at a
metronomic tempo with tightly clustered stack pressure; humans vary their pacing
and sit at a wider spread of effective stacks. The chunk vector is fed to a
calibrated ridge classifier (see model.py).
"""

from __future__ import annotations

from typing import Any, Dict, List

from poker44.detector import primitives as P

FEATURE_VERSION = "m18-ridge-tempo-1"

# Per-hand signals (from P.per_hand_matrix) aggregated across the chunk.
_CORE = [
    ("n_actions", ("mean", "std")),
    ("n_streets", ("mean", "std")),
    ("stack_mean_bb", ("mean", "std")),
    ("stack_std_bb", ("mean", "std")),
    ("aggression", ("mean", "std")),
    ("r_call", ("mean",)),
    ("r_check", ("mean",)),
    ("r_fold", ("mean",)),
    ("pot_growth_mean", ("mean", "std")),
    ("n_players", ("mean",)),
]

# Action-rhythm bigrams: fraction of consecutive action pairs of each type.
_BIGRAMS = [
    ("call", "call"),
    ("check", "check"),
    ("bet", "raise"),
    ("raise", "raise"),
    ("check", "bet"),
    ("call", "raise"),
]


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def feature_names() -> List[str]:
    names: List[str] = []
    for sig, stats in _CORE:
        for stat in stats:
            names.append(f"{sig}_{stat}")
    names.append("tempo_density_mean")
    names.append("tempo_density_std")
    for a, b in _BIGRAMS:
        names.append(f"bg_{a}_{b}")
    names.append("chunk_stack_mean_bb")
    names.append("chunk_stack_std_bb")
    names.append("chunk_stack_cv_bb")
    return names


def chunk_features(chunk: List[Dict[str, Any]]) -> List[float]:
    mat = P.per_hand_matrix(chunk)
    out: List[float] = []

    # Core per-hand tempo/stack signals, aggregated with the shared primitive.
    for sig, stats in _CORE:
        vals = mat.get(sig, [0.0])
        agg = P.aggregate(vals, prefix=sig, stats=stats)
        for stat in stats:
            out.append(agg[f"{sig}_{stat}"])

    # Tempo density: actions taken per street reached, per hand.
    na = mat.get("n_actions", [0.0])
    nst = mat.get("n_streets", [0.0])
    density = [a / s if s > 0 else a for a, s in zip(na, nst)]
    out.append(_mean(density))
    out.append(_std(density))

    # Action-rhythm bigrams across the whole chunk.
    from collections import Counter

    bigrams: Counter = Counter()
    for hand in chunk:
        bigrams.update(P.action_bigrams(hand))
    total_bigrams = max(1, sum(bigrams.values()))
    for pair in _BIGRAMS:
        out.append(bigrams.get(pair, 0) / total_bigrams)

    # Chunk-level stack-pressure view (all players, all hands), in big blinds.
    stacks: List[float] = []
    for hand in chunk:
        stacks.extend(P.starting_stacks_bb(hand))
    s_mean = _mean(stacks)
    s_std = _std(stacks)
    out.append(s_mean)
    out.append(s_std)
    out.append(s_std / s_mean if s_mean > 0 else 0.0)

    return out
