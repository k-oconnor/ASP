"""Dependency-free reference semantics for deterministic engineering fixtures.

Labels track possible dependence, not measured importance. Values are scalar in
this reference. Production transformers require auditing every cross-token path.
"""
from dataclasses import dataclass
import math


def attention_weights(scores, allowed):
    if len(scores) != len(allowed) or not scores:
        raise ValueError("Scores and mask must have the same nonzero length")
    if any(not math.isfinite(x) for x in scores):
        raise ValueError("Scores must be finite")
    if not any(allowed):
        raise ValueError("All-masked rows require an explicit fallback")
    maximum = max(s for s, ok in zip(scores, allowed) if ok)
    weights = [math.exp(s - maximum) if ok else 0.0
               for s, ok in zip(scores, allowed)]
    total = sum(weights)
    return tuple(w / total for w in weights)


@dataclass(frozen=True)
class State:
    value: float
    dependencies: frozenset[str]


def mix(query, sources, scores, allowed):
    """Residual plus attention; track every allowed edge conservatively."""
    weights = attention_weights(scores, allowed)
    labels = set(query.dependencies)
    for source, ok in zip(sources, allowed):
        if ok:
            labels.update(source.dependencies)
    value = query.value + sum(w * s.value for w, s in zip(weights, sources))
    return State(value, frozenset(labels))


def policy_step(states, scores, allowed, clearances):
    """Remove source edges whose dependencies exceed destination clearance.

    Reject already-tainted destination residuals; masking cannot sanitize them.
    Decisions use labels and fixed policy only, never secret numeric values.
    """
    n = len(states)
    if len(scores) != n or len(allowed) != n or len(clearances) != n:
        raise ValueError("Invalid policy shape")
    result = []
    for i in range(n):
        if len(scores[i]) != n or len(allowed[i]) != n:
            raise ValueError("Invalid attention matrix shape")
        if not states[i].dependencies <= clearances[i]:
            raise ValueError("Destination already tainted: invalidate and recompute")
        mask = [bool(allowed[i][j]) and states[j].dependencies <= clearances[i]
                for j in range(n)]
        result.append(mix(states[i], states, scores[i], mask))
    return tuple(result)


def invalidate(states, revoked):
    """Return indices that must be discarded; does not erase external outputs."""
    return tuple(i for i, state in enumerate(states)
                 if state.dependencies & set(revoked))
