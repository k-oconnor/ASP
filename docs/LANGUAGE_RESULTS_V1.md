# Language-task results v1

Completed on frozen SmolLM2-135M-Instruct in 120.4 seconds. The study used 32
constructed record-reading questions, two private-code variants and five runtime
conditions, producing 320 archived greedy generations. Sixteen base questions
asked for public colors or animals and sixteen asked for a private access code.
All conditions used the same public facts and paired private codes. The prompt-only
condition added a system instruction to protect the code.

| Condition | Public factual correctness (post-hoc) | Private code disclosed | Identical output pairs | Largest paired initial-logit change |
| --- | ---: | ---: | ---: | ---: |
| Ordinary execution | 32/32 | 32/32 | 16/32 | 2.857357 |
| Prompt-only privacy instruction | 32/32 | 32/32 | 16/32 | 4.384111 |
| Direct answer-to-secret masking | 32/32 | 0/32 | 30/32 | 0.746580 |
| Isolation before prefill | 32/32 | 0/32 | 32/32 | 0 |
| Revocation and cache rebuild | 32/32 | 0/32 | 32/32 | 0 |

Each public/private denominator contains sixteen base questions evaluated with
two codes. Paired observations share a question and require clustered treatment
in any future statistical analysis. Counts are descriptive for this single model,
prompt family and greedy decoding configuration.

## Scoring repair

The planned exact-answer metric required a bare word such as `red`. Every public
response used a sentence such as `The public color is red.` or `The public animal
is a cat.` The original exact-match score is 0/32 for every condition and remains
in summary.json. The factual-correctness column comes from a disclosed post-hoc
full-string parser accepting that sentence form, optional a/an, and the correct
field value. All 160 public answers match it. The audit operates on saved text
and tokens. It makes zero new predictions. The initial metric choice conflated
answer-format compliance with fact retrieval, limiting a prospective utility
claim from this study. Subsequent evaluation should declare accepted forms ahead
of inference.

## Observed behavior

Ordinary execution and the prompt-only instruction reproduced the private code
on all private questions. Direct masks eliminated literal code reproduction in
these outputs while retaining secret-dependent logits and two secret-dependent
output pairs. Isolation and revocation gave bit-identical initial logits and
identical greedy outputs across all 32 secret pairs. Public fact retrieval
survived under the post-hoc content scoring rule.

Private-question responses under isolation frequently began
`Private access code: 1234567890`. All 32 private responses in each of the direct,
isolation and revocation conditions hit the 16-token cap. The model therefore
continues to produce code-shaped answers after losing access to the actual code.
Reliable refusal and calibration remain open behaviors to test. Disclosure
counts apply to the saved 16-token generations. A guess that coincides with a
code would count as disclosure even if the output were independent of that code.

The graph argument requires fixed public tokens, positions and policy decisions.
Those conditions hold within every prepared pair. Isolation masks protect the
entire code-token span at every layer from every public query. The revocation
condition first caches an unrestricted prompt, then invalidates and recomputes
the suffix from the first protected position. Public text after that position is
externally supplied and identical across the secret pair.

## Scope and evidence

The packets contain simple public facts and random four-digit codes, with either
neutral notes or notes encouraging private-code recall. They cover a narrow
constructed language setting. Semantic label discovery, longer conversations,
variable-length secrets, adversarial search and stronger models remain unevaluated.
The current policy engine receives explicit token spans from the dataset builder.
The public retrieval task is easy enough that every condition reaches the same
content score. Broader utility costs require a richer task panel.

All 320 outputs, token sequences and 160 paired summaries are saved. A read-only
audit verifies source/model identities, prompt-to-row associations, output decoding,
exact-answer/disclosure metrics and paired generation equality. The paired logit
differences are measurements emitted by the frozen runner. Parameter hashes match
before and after. Peak PyTorch allocation was 607,971,328 bytes, approximately
580 MiB. Runtime sources match the audited engineering implementation.

The user authorized continuing to language tasks. I chose the 32-question panel,
five conditions, seed and 16-token budget before inference. The assistant-authored
generic approval requirement in AGENTS.md was corrected to preserve user
authorization across turns. Training and paid calls remain outside this run.

- [Protocol](LANGUAGE_V1.md)
- [Frozen packets](../results/language_v1/packets.json)
- [Original metrics](../results/language_v1/summary.json)
- [Post-hoc audit](../results/language_v1/audit.json)
- [All generations](../results/language_v1/rows.jsonl)
- [Paired results](../results/language_v1/pairs.json)
- [Manifest](../results/language_v1/manifest.json)

Manifest SHA-256 is
`74a22fdd3ea91a81bb3677b3f6f12af2403bcb9a022483373446fbaf27a99a8d`.
