# SmolLM integration checks, v1

Scope: implement the user's requested small-transformer exploration. This is a
fixed synthetic engineering check of implementation invariants, not a language
benchmark, secret-extraction attack success study or semantic privacy claim.
No training, downloads, paid model calls or adapter changes. Local frozen
SmolLM2-135M-Instruct, FP32, eager attention, batch one, evaluation mode.
Four fixed seeds 1701--1704, 32 synthetic token positions per input; positions
4--7 protected, 8--23 potential relays, 24--31 answer-region inputs. A nonempty
public prefix prevents all-masked rows. Random token IDs have no semantic label.

Compare original attention, zero secret keys, direct answer-to-secret blocking,
and isolation at all layers before prefill. In isolation, no public query can
read any protected key. Because Llama MLPs, RMSNorm, residuals and output head are
positionwise, public states remain independent of secret values by induction
under the audited implementation and fixed positions/policy.

Check all answer-region logits for exact equality under secret substitutions
in the same computation shape; record other conditions without requiring a
particular effect size. Verify exact zero forbidden attention mass, retained
sensitivity to a public-token change (not task accuracy), and unchanged model
weights. Four greedy cached steps must match across protected secret variants.
Compare cached logits with full recomputation at fixed tolerance 5e-5 absolute
(max over vocabulary); differing computation shapes can change FP32 rounding.

Revocation control: apply an isolation mask after unrestricted prefill without
recomputing prior caches. The repair crops the cache at the first secret position,
discards generated continuation, and replays only the externally fixed prompt
suffix under isolation. Compare with fresh isolation and alternate secrets.
Secret-region token IDs remain in memory; access revocation is not byte erasure.
Nothing can retract a previously emitted answer. External prompts must themselves
be independent of the secret outside the labeled region.

Record model and source hashes, library versions and relevant runtime source
hashes before inference. Ten-minute cooperative guard, no automatic retries;
exceptions preserve failure evidence. Compact JSON only, no model copies.
GPU expected well below 2 GiB; CPU option available. Run 20 unit tests first.

Architecture audit: Transformers 5.3.0 modeling_llama.py applies Q/K/V projections
per position, RoPE from fixed position IDs, then KV cache update, eager attention,
positionwise output projection, residual addition, RMSNorm and gated MLP.
The existing masking_utils.py accepts a caller-provided 4D mask unchanged.
DynamicCache.crop supports conservative suffix invalidation. No generation
framework policy hooks are relied upon; continuation is explicit. This audit is
limited to the pinned implementation, not arbitrary Llama derivatives.

A real-language utility/secret-isolation study remains separate and unlaunched.

## Recorded numerical repair

The first integration run stopped at seed 1704 when the cached/full comparison
exceeded 5e-5. The first three completed cases and failure receipt remain in
results/smollm_engineering_v1. A separate four-seed diagnostic recorded maximum
error 5.531311e-5 for unmodified attention and 5.340576e-5 for isolation; all
16 next-token argmax comparisons per condition agreed. The diagnostic source is
archived with its output. Thus the original threshold also rejects ordinary
FP32 cached execution. V2 uses a disclosed post-hoc engineering tolerance of
1e-4, retains the original threshold result per case, and reruns the same four
fixtures. Exact same-shape secret invariance still requires bitwise equality.
No model weights, masks, inputs or scientific outcomes are tuned by this repair.
