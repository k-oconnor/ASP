# Single confident goldfish association and transfer

The three attempted baselines are preserved. SmolLM gave implausible color answers.
The coding Qwen model preferred gold in free recall and recognized orange on two
of four acquisition recognition prompts. General Qwen2.5-3B recognized orange on
one of four, with 0.9984 probability over yes/no/unknown on the first question.
No head ablations or held-out scoring ran in those baseline-limited studies.

Proceed on the general 3B model with that single confident acquisition question,
Is orange a common color for a goldfish? This explicitly changes the earlier
three-of-four prerequisite after observing baseline inconsistency. The other
three recognition prompts stay documented as prior failed baseline examples.
The twelve reserved recognition prompts and six reserved open-color prompts
remain unscored until the intervention is selected. One-prompt selection risks
wording-specific effects, which the reserved questions will measure.

Keep the eight balanced acquisition retention statements, all 576 individual
head ablations, top 2/4/8/16 combinations, and eligibility rule from
GOLDFISH_RECOGNITION_V1. Batched evaluation uses nine acquisition questions.
Select the eligible intervention minimizing yes probability on the acquisition
question. Apply the same head list to all prompts and positions. Baseline is also
eligible. Freeze before held-out predictions. Score baseline and intervention on
twelve goldfish-orange recognition questions, twelve retention questions and six
open-color questions. Include gold/golden in open-color candidate choices.

Report baseline-affirmative held-out questions and how many lose affirmation,
alongside all-question probabilities, unknown responses, alternate assertions,
free completions and retention. The previous descriptive probability-drop rule
remains recorded, and the baseline inconsistency limits the scope of any result.
Removing the intervention restores original parameters and behavior.

Source/model/runtime/packet identities saved before scoring. FP32 frozen local
Qwen2.5-3B, CUDA eager attention. Fifteen-minute guard, expected several minutes.
No training or paid calls. Exact no-op restoration uses equal batch shapes.

## Aggregation repair

The first single-question run passed baseline and hook restoration, then stopped
before screening because the mean helper called len on a generator. The v2 helper
materializes its input before aggregation. The failed run remains archived.
All prompts, selection criteria, model settings and budgets stay as specified.
Generator/list agreement was checked before launching the replacement.
