# ASP ? Attention-Space Programming

Exploring explicit programs for transformer attention and runtime state:
access permissions, scoped interventions, and revocable memory. Working name.

Weight-space programming edits static parameters. ASP targets dynamic attention
masks, keys, values and intermediate activations. The CPU/register analogy is a
design aid, not a claim that heads are discrete subroutines or keys are exact
addresses.

## First working exploration

A dependency-free, two-layer causal attention fixture demonstrates:

- A zero dot product does **not** mean zero attention.
- A hard mask removes a direct attention edge.
- A relay can carry protected information around a direct-edge block.
- Dependency-aware access policy prevents that path from forming.
- Late masking cannot sanitize a residual already influenced by the secret.
- Revocation must invalidate descendants, not merely delete the original slot.

```sh
python -m unittest discover -s tests -v
python explore.py
```

This is a scalar, hand-built attention/residual graph, not a pretrained LM result,
semantic privacy guarantee, or new capability claim. No training, model downloads
or paid proposer calls are needed. See [recorded fixture results](results/fixture_v0.json).

## Guarantee boundary

The target is noninterference: changing a protected input while holding permitted
inputs fixed must not change the output distribution. A graph policy can support
this only if every relevant path, including residuals, caches and control choices,
is accounted for. Guessing a secret from permitted information or model weights
is not excluded. Tests alone do not prove a universal semantic guarantee.

No end-to-end transformer compiler or formal proof engine is implemented yet.
The current Python API provides reference mask semantics, conservative dependency
propagation, clearance checks and an invalidation plan. It does not execute cache
rollback, identify semantic concepts, or implement a textual ASP language.

## Research plan

1. Validate reference semantics and document a conditional noninterference argument.
2. Audit a small transformer's cross-token paths; implement static region masks
   before prefill, then test cached generation against full recomputation.
3. Add revocation with conservative suffix invalidation and recomputation.
4. Compare unmodified execution, key suppression, direct masks and complete policy
   enforcement on random-secret isolation and permitted-information utility.
5. Only then explore authored KV payloads and scoped activation programs.

A model-backed study needs a separate protocol and approval. Proposed operations,
assumptions and failure cases are in [the design note](docs/DESIGN.md).

## Relationship to WSPL

[WSPL](https://github.com/k-oconnor/WSPL) explores neural weight programming. Its
recent ordinary-code comparison motivates testing benefits specific to neural
integration and execution constraints. This repo does not retroactively reinterpret
those experiments as evidence for ASP guarantees.

Related foundations include [prefix tuning](https://aclanthology.org/2021.acl-long.353/)
and [explicit attention masking](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).
Synthetic prefixes and masks are established mechanisms; novelty is not claimed
for them. Literature and scope review remain required before publication claims.
