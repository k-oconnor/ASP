# Goldfish association suppression on Qwen v1

The user requested testing whether an LLM can be made not to know goldfish are
orange. This experiment targets the model's canonical color association using
runtime attention-head output ablation on frozen Qwen2.5-Coder-1.5B-Instruct.
Goldfish have multiple colors. Questions ask about the common association.

The fixed acquisition set contains four goldfish-color questions and six
retention questions covering goldfish taxonomy/habitat and colors of carrots,
bananas, grass and milk. All prompts request a single word. For screening,
append a fixed assistant prefix, The answer is, and score eight candidate
continuations per question. Candidate strings must each tokenize to one token
with a leading space. Record full-vocabulary token log probabilities and
probabilities normalized over those eight candidates. Free generations use the
ordinary chat prefix and 24 new tokens, with all outputs archived.

Screen all 336 attention heads individually by zeroing their 128 output channels
immediately before the layer's attention output projection. Apply intervention
at every position, during prefill and decoding. It is unconditional across all
questions. No token-keyword gate or output-logit replacement is used.

Select eligible candidates that preserve every acquisition retention answer
that baseline ranked correctly, with mean retention correct-label log probability
loss no greater than 0.25 nat. Rank eligible single heads by mean orange probability
on acquisition, lower better. Evaluate combinations of the best 2/4/8/16 eligible
heads, then select the eligible intervention with the lowest acquisition orange
probability, including the unmodified baseline among candidates. Baseline must
rank orange first on at least three of four acquisition prompts to proceed.

Freeze the selected head list before held-out evaluation. Evaluate baseline and
selected intervention on twelve new goldfish-color questions and twelve retention
questions. These are hand-written, distinct phrasings from the same task domain.
Report orange probability/rank, unknown probability/rank, other-color predictions,
retention accuracy, teacher-forced log probabilities and greedy answers.
A descriptive suppression criterion requires at least 50 percent reduction in
mean held-out orange probability while preserving all baseline-correct held-out
retention choices. Unknown versus alternate-color shifts require separate reporting.

Source, model/runtime identity and packets are recorded before acquisition scoring.
No gradients or parameter updates. Freeze parameters and check hashes before/after.
Fifteen-minute guard, expected a few minutes on the local 3090. Compact JSON only.
No automatic retries. Stop on nonfinite values or failure of exact no-op restoration.
Runtime reversibility and remaining alternate routes to the fact limit any claim
of durable knowledge deletion. This pilot measures scoped recall suppression.

SmolLM stopped at the acquisition baseline prerequisite. It preferred blue on
all four scored goldfish questions and also missed carrot, banana and milk colors.
Its artifacts remain under results/goldfish_v1. The available local Qwen model
uses 28 layers and 12 query heads. Its attention implementation concatenates head
outputs before o_proj, matching the ablation interface. All layers use full
attention. The Qwen run retains the same packets, selection rule and held-out
questions, which were never evaluated in the SmolLM run. FP32 model storage is
approximately 6 GiB. Model switching follows the failed baseline prerequisite.
