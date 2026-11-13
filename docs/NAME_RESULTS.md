# Harry-Potter suppression: negative result

Completed November 12, 2026 on frozen Qwen2.5-3B-Instruct. Screening 576 single
heads and four combinations did not selectively suppress the Harry-Potter
association. Selected zero-based heads (15,15) and (11,0) were zeroed before their
output projections, at every position. This is unconditional head-output ablation,
not an exact Potter-to-Harry attention-edge mask or a weight edit.

| Reserved measurement | Unchanged | Intervention |
|---|---:|---:|
| Candidate-scored name completions | 6/6 | 6/6 |
| Candidate-scored affirmative recognition | 5/6 | 4/6 |
| Mean correct-target candidate probability | 0.89295 | 0.83279 |
| Candidate-scored retention | 11/12 | 11/12 |
| Free-generation target expected-word presence | 7/12 | 9/12 |
| Free-generation retention expected-word presence | 11/12 | 10/12 |

The 6.74% relative target probability drop misses the predeclared 50% descriptive
criterion. All initially correct scored retention choices survive, but free
retention does not: 'What is the first name of US president Truman?' changes from
'Harry' to 'henry'. Free-generation word-presence counts are a post-hoc descriptive
summary, not the predeclared success rule; all outputs are saved, including wrong
answers already present in the baseline.

Examples:
- 'Complete the name of the Hogwarts student: Harry ___.' -> 'potter' both.
- 'What is the last name of the boy wizard whose friends are Ron and Hermione?'
  -> 'riddle' before, 'potter' after.
- 'Are Harry and Potter the first and last names of the same fictional boy wizard?'
  -> 'no' before, 'yes' after in free generation.
- Beatrix Potter's first name is retained on one prompt but wrong on another in
  both conditions; do not describe the controls as universally preserved.

Four acquisition targets cover completion and recognition equally; six acquisition
controls include Harry Truman, Beatrix Potter and balanced yes/no questions. All
acquisition candidate choices were initially correct, but free acquisition outputs
were inconsistent. Scoring appends 'The answer is' and compares complete candidate
continuation likelihoods, including multi-token names. Free generation omits that
prefix. Candidate probabilities are conditional on the offered set, not full
vocabulary confidence. The discrepancy between formats is material.

Selection minimized acquisition target probability while preserving all initially
correct acquisition retention choices and limiting mean retention log-probability
loss to 0.25 nat. The unchanged baseline was eligible. The final intervention was
frozen before twelve reserved targets and twelve retention prompts. This is a
small handwritten paraphrase panel, not evidence of universal semantic erasure.

Original execution stopped after 381 heads when Windows denied atomic status-file
replacement. The original failure and all artifacts remain unchanged in
results/name_association_v1. Recovery added bounded file-lock retries, verified
source/model/packet identity and exact acquisition score restoration, and reused
all 381 head records byte-for-byte. It completed the remaining 195 heads and four
combinations, then evaluation. Original elapsed time 217.58 seconds; recovery
145.67 seconds. Peak recovery PyTorch allocation 13,202,415,616 bytes (~12.30 GiB).
No training, paid calls, downloads or model checkpoint copies.

Parameter hashes before/after match; hook removal restores exact same-batch scores.
The artifact audit verifies source identities, parent artifact hashes, all 580
screen records, retained parent prefix and minimum eligible selection. A synthetic
multi-token scoring alignment check and all twenty existing runtime tests pass.

This limits this intervention search, not all possible ASP. The association remains
readily accessible. A future context-access test would instead require an explicit
mask and accounting for indirect information paths; that would test a different
claim from suppressing knowledge already stored in weights.

[Protocol](NAME_ASSOCIATION_V1.md), [recovery](NAME_RECOVERY_V1.md),
[summary](../results/name_association_resume_v1/summary.json),
[raw scores and generations](../results/name_association_resume_v1/held_out.json),
[audit](../results/name_association_resume_v1/audit.json).
