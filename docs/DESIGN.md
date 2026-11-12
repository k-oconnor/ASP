# Runtime design and first exploration

## Proposed operations

| Operation | Contract | Current status |
| --- | --- | --- |
| deny_read(destination, source) | Remove specified attention edges | Reference semantics and static Llama region masks |
| require_clearance(destination, labels) | Reject disallowed source dependencies and tainted residuals | Reference Python implementation |
| replace_value(slot, payload) | Scoped tensor replacement, no semantic promise | Proposed |
| force_read(query, slot) | Override one head distribution, not model-wide execution | Proposed |
| revoke(label) | Identify descendants, invalidate then recompute | Reference plan plus conservative Llama suffix rebuild |
| rollback(scope) | Restore runtime state; cannot retract visible output | Proposed |

No parser is implemented. Masks operate before normalization. All-masked rows
raise an error until the caller defines a safe source/fallback. Zeroing keys is
not access revocation. Projection removes a linear component, not an identified
semantic feature. A replacement value has no universal concept interpretation.

## Conditional noninterference argument

At initialization, label each state with all inputs that may influence it.
For each deterministic node, propagate the union of input dependencies, including
residual inputs, queries, keys, values, and control decisions. The reference
fixture uses constant scores; its mix propagates query and all permitted source
labels even if a numeric attention coefficient underflows to zero.

By induction on this acyclic graph, a node whose dependency set excludes secret S
is independent of S, when other inputs, graph structure and randomness are fixed.
Enforce destination clearance on both residuals and every admitted source.
This is a hand-written conditional argument, not a machine-checked proof.

Applying it to an LM requires accounting for positional encodings, all layers and
heads, cross-token operations, caches, autoregressive outputs fed back as inputs,
and data-dependent policy decisions. A secret-dependent mask, length, position,
termination decision or choice of public prompt can leak without a value edge.
Timing and resource side channels are outside the reference model. In a stochastic
implementation, use secret-independent randomness; the desired conclusion then
concerns the distribution. Numeric equality on finite probes is supporting
implementation evidence, not a proof of the architecture-wide claim.

## Fixture

Three positions: secret, public relay and public answer. Two synchronous causal
layers add an attention result to each residual. The answer never directly reads
the secret, but the relay does. The second layer can therefore leak via the relay.
Enforcing public clearance from the beginning blocks the relay's read. Attempting
to apply the policy after that read fails: the relay residual is already tainted.

The unrestricted graph has secret dependence at all three final positions, so
revocation marks all three for invalidation. In the protected graph, the public
signal survives. This is a correctness fixture with a chosen rule, not an
experiment demonstrating learned behavior or model usefulness.

## Language-task study design

Freeze a small, locally available decoder; specify exact model/runtime identities.
Use fresh random secrets, separately controlled public facts, and relay positions.
Implement policies before prefill. Compare cached decoding with full recomputation.
Include late revocation and an unchanged execution reference. Record output-logit
sensitivity to secret substitutions, forbidden-edge weights, retained public task
accuracy, latency and memory. Report policy enforcement separately from semantics.

No attention-derived access decision should inspect the secret's value. Do not
smuggle a task solver into the policy engine. Define allow/deny regions explicitly
for this first test; semantic region detection is a separate research problem.

Full-model synthetic engineering checks now exist; see [SmolLM results](SMOLLM_RESULTS.md). These do not replace the proposed language-task study.

The first bounded language-task study is complete. See [the results and scoring repair](LANGUAGE_RESULTS_V1.md). Longer tasks and broader utility evaluation remain open.
