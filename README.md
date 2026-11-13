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

## Pretrained transformer integration

The frozen SmolLM2-135M-Instruct integration is implemented and checked on four
fixed synthetic token sequences. Isolation from prefill produced bit-identical
protected logits under secret substitutions; direct masks and key-zeroing did
not. Late masking left dependence in the cache; suffix invalidation/recomputation
removed it in these checks. Model weights stayed unchanged. All 20 unit tests pass.

These are implementation checks, not semantic privacy or language-utility results.
Cached/full FP32 agreement uses a disclosed post-hoc tolerance; the original
failure is preserved. See [results and limitations](docs/SMOLLM_RESULTS.md).

Model integration requires the optional versions in `requirements-model.txt` and
an existing local model directory. It does not download weights automatically.

```sh
python check_pretrained.py --model /path/to/SmolLM2-135M-Instruct --device cuda --output results/new_engineering_check
```

The stdlib-only fixture remains available without model dependencies via
`python explore.py` and `python -m unittest discover -s tests -p test_runtime.py`.

## Language-task exploration

A paired record-reading study completed 320 generations on frozen SmolLM2-135M.
Ordinary execution and a prompt-only privacy instruction disclosed the private
code on 32/32 private-question inputs. Direct masking, isolation and revocation
disclosed it on 0/32. Direct masking retained secret-dependent logits. Isolation
and revocation produced bit-identical initial logits and identical outputs across
all 32 secret pairs.

All five conditions answered the public facts correctly on 32/32 inputs under a
post-hoc sentence parser. The originally planned bare-word metric scored 0/32,
because the model answered in sentences. Both scores are retained. Isolated
private-question outputs often invented a code and hit the generation cap.

The panel contains 16 public and 16 private base questions, each with two codes.
See the [full results and scoring repair](docs/LANGUAGE_RESULTS_V1.md),
[protocol](docs/LANGUAGE_V1.md), and [saved generations](results/language_v1/rows.jsonl).

## Stored goldfish-color association

A subsequent experiment searched for attention-head ablations that suppress a
known goldfish-orange response on frozen Qwen2.5-3B-Instruct. Eight selected heads
reduced yes answers on reserved recognition prompts, while ordinary open color
questions answered orange on 6/6 prompts, up from 4/6. All twelve scored nearby
retention facts remained correct. The association stayed accessible.

Selection used one confident acquisition question after broader baseline checks
showed inconsistent knowledge. Model changes, the omitted gold choice in the
initial screen, and an aggregation repair are documented with the original runs.
See the [full goldfish results](docs/GOLDFISH_RESULTS.md).

## Guarantee boundary

The target is noninterference: changing a protected input while holding permitted
inputs fixed must not change the output distribution. A graph policy can support
this only if every relevant path, including residuals, caches and control choices,
is accounted for. Guessing a secret from permitted information or model weights
is not excluded. Tests alone do not prove a universal semantic guarantee.

No end-to-end transformer compiler or formal proof engine is implemented yet.
The Python API provides reference dependency tracking plus a narrow Llama runtime
with static region masks and conservative cache invalidation/recomputation. It
does not identify semantic concepts or implement a textual ASP language.

## Research plan

1. Validate reference semantics and document a conditional noninterference argument.
2. Implement static region masks and cache checks on a small transformer (initial
   SmolLM engineering checks complete).
3. Add revocation with conservative suffix invalidation and recomputation
   (implemented in the narrow Llama runtime).
4. Compare unmodified execution, key suppression, direct masks and complete policy
   enforcement on random-secret isolation and permitted-information utility.
5. Only then explore authored KV payloads and scoped activation programs.

Each study records its protocol, source identity and execution budget. Proposed operations,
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

## Name-association suppression

A frozen Qwen2.5-3B screen of 576 heads plus four combinations failed to suppress
Harry-Potter reliably. Selected two-head ablation preserves all six scored target
name completions; scored recognition falls 5/6 to4/6. Free target recall instead
increases7/12 to9/12, and one free retention answer changes Harry Truman's first
name to Henry. Candidate-scored retention stays11/12. No forgetting claim.
See [full results, recovery and artifacts](docs/NAME_RESULTS.md).

## Post-prefill context revocation

A 160-generation SmolLM study compares actual cached-key zeroing, late masking,
and cache invalidation/recomputation on paired fictional surnames. Unchanged
execution disclosed14/16 surnames; all interventions disclosed0/16 and retained
16/16 public-color answers. But zeroing keys and late masking still produced
secret-dependent logits. Only rebuilding under isolation (and isolation from the
start) gave exact paired logits16/16, with zero protected attention. This tests
supplied-context access, not forgetting pretrained knowledge.
See [results and limitations](docs/CONTEXT_REVOCATION_RESULTS.md).

## Literal term-span access

Whole-word Potter matching (case-insensitive, all token pieces and repeated mentions)
plus cache rebuilding reduced literal Potter outputs4/4 to0/4 and clue-prompt Potter
outputs3/4 to0/4 on frozen SmolLM. Public color word presence4/4 persisted; some
answers were malformed or invented names. Late masking retained paired logit
dependence; rebuilding/early isolation gave exact paired logits12/12. This is
prompt-span access control, not an output ban or pretrained knowledge erasure.
See [full results and limitations](docs/TERM_ACCESS_RESULTS.md).

## Prior art

Span isolation, noninterference checks and cache replay have close precedents in
2026 research. Our current experiments provide an independent implementation and
small-scale validation of those mechanisms. The literature note maps each overlap,
records verification limits, and identifies the comparison needed before claiming
novelty for a compositional ASP interface.
See [prior art and contribution scope](docs/PRIOR_ART.md).
