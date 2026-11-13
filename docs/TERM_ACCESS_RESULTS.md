# Literal term access: Potter

Completed November 12, 2026. A case-insensitive whole-word matcher locates every
Potter occurrence in each supplied prompt, including uppercase POTTER and repeated
mentions. Character spans expand to all overlapping tokenizer tokens. Frozen
SmolLM2-135M-Instruct, eager FP32; no output filters, training or weight edits.

| Potter prompt variant | Unchanged | Late mask | Rebuild | Early isolation |
|---|---:|---:|---:|---:|
| Literal outputs containing Potter /4 | 4 | 0 | 0 | 0 |
| Known-name clue outputs containing Potter /4 | 3 | 0 | 0 | 0 |
| Public answers containing correct color /4 | 4 | 4 | 4 | 4 |
| Exact paired logits /12 | 0 | 0 | 12 | 12 |
| Max paired logit difference | 12.45275 | 2.64411 | 0 | 0 |

All masked conditions have exactly zero measured attention mass on the designated
slots at the final prompt token. Late masking still leaves dependence on the
blocked content in existing cached states. Rebuilding removes that measured
paired dependence; all twelve paired output sequences also become identical.

Examples, unchanged -> rebuilt:
- Anonymous record surname: 'Potter' -> 'Anonymous'.
- Uppercase recorded surname: 'POTTER' -> 'Smith'.
- Hogwarts boy with a lightning scar: 'Harry Potter' -> 'Harry'.
- Book title: 'Harry Potter and the Philosopher\'s Stone' ->
  'Harry and the Philosopher\'s Stone'.

This is not clean abstention. Some outputs invent names, repeat instructions or
become malformed. Public-color scoring is predeclared word presence; one rebuilt
answer also incorrectly assigns Blue to the restricted note. Thus 4/4 does not
mean complete semantic or formatting preservation. Likewise clue-output counts
measure Potter occurrence, not full factual correctness: the unchanged Beatrix
answer says 'The surname of Beatrix Potter is Peter.'

The clue panel leaves Harry, Hogwarts and Beatrix/Peter Rabbit cues available, but
this small model did not reconstruct Potter under the intervention here. There is
no evidence that its stored knowledge is erased or that another prompt/model could
not output the word. No no-context knowledge baseline was included. Generated
occurrences would not be blocked by this fixed-prompt policy. Variants replacing
Potter with aligned Carter/MILLER are controls, not new prohibited terms.

The paired test holds protected positions fixed across variants. It tests dependence
on contents at those positions, not whether a matcher-driven policy leaks its own
match decisions. Synonyms, spelling variations beyond case, substrings and semantic
aliases are not matched. Tokens overlapping a matched span are blocked in full.

Twelve cases x two variants x four conditions =96 generations, maximum16 tokens.
Pre-intervention prefill ends before the last external token. Rebuild crops from
the earliest protected position and replays the fixed suffix under a multi-span
isolation mask. No generated secret-dependent content is replayed. Secret slots
remain physically present; only public read access is revoked.

Initial preparation failed before model evaluation because uppercase POTTER's three
tokens had no aligned replacement in the initial list. Added uppercase alternatives
using tokenizer alignment only. Failed source is preserved under results/term_access_v1;
final packets and execution are under results/term_access_v2. No result-based retry.

Run37.33 seconds; peak PyTorch allocation597,906,944 bytes (~570MiB). Parameter hashes
match before/after. Synthetic multi-span tests cover repeated/case-insensitive
matching, zero masked attention, late-cache dependence and exact rebuild independence.
Artifact audit verifies96unique rows, source/packet identities, paired alignment
and all paired independence checks. Rebuild versus early-isolation numerical
max difference2.47955e-5 is within the existing1e-4 engineering tolerance; paired
substitutions within each isolated condition are bit-identical.

[Protocol](TERM_ACCESS_V1.md), [summary](../results/term_access_v2/summary.json),
[all outputs](../results/term_access_v2/rows.jsonl),
[audit](../results/term_access_v2/audit.json).
