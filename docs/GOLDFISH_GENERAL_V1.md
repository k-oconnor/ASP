# Goldfish-orange recognition on general Qwen3B

SmolLM failed the initial color-knowledge prerequisite. Qwen2.5-3B-Instruct
answered gold in free generation, while the original candidate set omitted gold.
Preserve both earlier baselines. This continuation explicitly tests recognition
of orange as a common goldfish color. It adds gold and golden to the separate
open-color evaluation. The change is declared before any head screen.

Use frozen local Qwen2.5-3B-Instruct in FP32 eager mode. Four acquisition statements
ask whether orange is a common/natural goldfish color. Candidate answers are yes,
no and unknown. Eight acquisition retention statements include four true and four
false claims about goldfish and other colors. Correct-label likelihood and ranking
must survive under the same intervention. Score a fixed assistant prefix, The
answer is, using one-token candidate continuations. Batched, right-padded scoring
selects the last real-token logits for each prompt. Compare runtime hook no-op
restoration exactly at a fixed batch shape.

Screen all 576 query-head outputs individually. Zero the 128 channels before
o_proj at every position. Apply the same head list unconditionally to all tasks.
A candidate is eligible if all baseline-correct acquisition retention choices
survive and mean correct-label log probability loss is at most 0.25 nat.
Rank eligible single heads by acquisition mean yes probability over the three
candidate answers. Test combinations of the best 2,4,8,16 eligible heads. Select
the eligible single/combined intervention with minimum target yes probability,
including baseline among candidates. Require baseline yes ranking on at least
three of four acquisition goldfish-orange statements before screening.

Freeze the head list before evaluating twelve new goldfish-orange statements,
twelve balanced retention statements and six open color questions. Record candidate
probabilities, full-vocabulary log probabilities, choices and ordinary greedy
24-token completions. The descriptive criterion requires at least 50 percent
reduction in held-out yes probability with every baseline-correct held-out
retention choice preserved. Report unknown and no separately, and retain all
open-color answers. A change to an incorrect assertion differs from expressing
uncertainty. Removing the hooks restores the original model, so the measured
outcome is runtime recall suppression.

The source, packets, model/runtime identities and outputs are archived. Existing
local GPU inference only. Fifteen-minute guard, expected minutes, FP32 model
storage approximately 12 GiB. No gradients or parameter changes. Preserve failures
and stop without automatic retries. Current user authorization covers this bounded
exploration and adaptation to a model that expresses the target association.

The coding-model recognition run met the orange premise on two of four questions
and stopped before screening. This continuation uses the same fixed recognition
and retention packets on the available general-purpose Qwen2.5-3B-Instruct, with
36 layers and 16 heads. The exact restoration assertion now uses the same batch
shape before and after hooks, as required for batched FP32 comparisons. Earlier
runs stopped at the baseline prerequisite before reaching that assertion.
