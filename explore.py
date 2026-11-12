"""Deterministic hand-built attention fixture; no pretrained model benchmark."""
import json
from asp.runtime import State, attention_weights, mix, policy_step, invalidate


def fixture(secret, public=2.0, protected=False):
    # Positions: secret, public relay, public answer. Causal two-layer attention.
    states = (State(secret, frozenset({"secret"})),
              State(public, frozenset({"public"})),
              State(0.0, frozenset()))
    scores = ((0., 0., 0.),) * 3
    # Answer cannot read secret directly; relay can, unless policy removes it.
    allowed = ((True, False, False), (True, True, False), (False, True, True))
    clearances = (frozenset({"secret", "public"}),
                  frozenset({"public"}), frozenset({"public"}))
    history = [states]
    for _ in range(2):
        if protected:
            states = policy_step(states, scores, allowed, clearances)
        else:
            states = tuple(mix(s, history[-1], scores[i], allowed[i])
                           for i, s in enumerate(history[-1]))
        history.append(states)
    return history


def report():
    secret_values = (-10., 0., 10.)
    return {
        "kind": "deterministic engineering fixture, not an LM benchmark",
        "zero_score_attention": attention_weights((0., 0.), (True, True)),
        "hard_mask_attention": attention_weights((0., 0.), (False, True)),
        "secret_values": secret_values,
        "direct_block_only_answers": [fixture(s)[-1][2].value for s in secret_values],
        "dependency_policy_answers": [fixture(s, protected=True)[-1][2].value
                                      for s in secret_values],
        "protected_public_input_sensitivity": [fixture(10., p, True)[-1][2].value
                                                for p in (1., 2., 3.)],
        "revoke_secret_invalidates_final_positions": invalidate(fixture(10.)[-1], {"secret"}),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
