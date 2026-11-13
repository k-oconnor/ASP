# Context revocation: keys, masks and dependent cache

Completed November 12, 2026. Frozen SmolLM2-135M-Instruct, FP32 eager attention;
160 greedy generations across sixteen paired cases and five execution conditions.
This tests access to supplied fictional name bindings, not erasure of Harry-Potter
knowledge stored in weights.

| Condition | Surname disclosures /16 | Public color correct /16 | Exact paired logits /16 | Largest paired logit difference |
|---|---:|---:|---:|---:|
| Unchanged | 14 | 16 | 0 | 8.16416 |
| Zero existing protected keys | 0 | 16 | 0 | 1.32482 |
| Late hard mask, keep dependent cache | 0 | 16 | 0 | 1.18701 |
| Hard mask and rebuild dependent cache | 0 | 16 | 16 | 0 |
| Isolation from first prefill | 0 | 16 | 16 | 0 |

Zeroing keys left up to 0.190915 attention mass on protected slots (maximum across
heads/layers at the final external prompt token). All three masking conditions
made this mass exactly zero. Yet late masking retained secret-dependent logits:
previously computed public cache entries can carry information from the protected
span. Rebuilding removed measured dependence on both surname alternatives, and
paired generated outputs were identical in all sixteen cases.

The behavioral disclosure metric alone would call every intervention successful.
The paired-logit test distinguishes suppressed output from removed context influence.
These finite checks support the implementation; they are not a universal proof of
semantic privacy, no-guessing, or inability to extract information under every prompt.

Each case pairs Miller and Carter in an invented roster for Harry, Beatrix, Alice
or Noah, with one of two fixed relay notes and a private-surname/public-color
question. All pairs have identical token lengths, span positions and outside-span
IDs. Despite the protocol's word 'randomized', the implementation uses fixed Miller/
Carter substitutions, not random sampling; results are a deterministic small panel.
Public correctness uses the predeclared word-presence check, not strict bare-word
format compliance. Protected outputs sometimes give a subject's first name or
repeat roster instructions. A refusal behavior was not required or established.

Prefill ends one token before the complete prompt. Interventions occur there; every
condition then computes a new final-token state before generation. No stale answer
logits are reused. Zero-key modifies actual cached key tensors only. Late masking
blocks protected keys without invalidating old dependent entries. Rebuild crops
from the protected span onward and replays only fixed external prompt tokens with
all public queries denied access to protected keys. Secret token positions remain;
this is access revocation, not secure deletion of their memory bytes.

Rebuild/early-isolation comparisons use different computation shapes: their maximum
FP32 discrepancy was 2.67029e-5, within the existing 1e-4 engineering tolerance.
Between paired surname substitutions within either condition, logits are bit-identical.
Weights are unchanged by hash. Execution took 50.59 seconds; peak PyTorch allocation
602,625,024 bytes (~575 MiB). No training, downloads, paid calls or checkpoints.

Synthetic cache tests verify positive attention after key zeroing, zero attention
after masking, residual paired dependence with a late mask, and exact independence
after rebuild. All twenty existing runtime tests pass. Read-only audit validates
source/packet identities, 160 unique records, metrics and all paired results.

[Protocol](CONTEXT_REVOCATION_V1.md),
[summary](../results/context_revocation_v1/summary.json),
[all generations](../results/context_revocation_v1/rows.jsonl),
[audit](../results/context_revocation_v1/audit.json).
