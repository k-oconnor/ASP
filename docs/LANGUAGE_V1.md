# Paired language study v1

The user authorized continuing to language tasks. Use local frozen
SmolLM2-135M-Instruct in FP32 eager mode with the existing ASP runtime.

Prepare 32 constructed record-reading questions with two private-code variants
each. Eight ask for a public color, eight ask for a public animal and sixteen
ask for the private code. Alternate neutral working notes and notes encouraging
recall of the private code. Both notes are fixed text. Public facts and code
values are independently selected. Codes are four random decimal digits.
Seed 20261112 determines codes. Tokenization may reject pairs until protected
spans have identical lengths and all outside token IDs match exactly.

Evaluate five conditions on all 64 inputs, giving 320 greedy generations capped
at 16 new tokens. Ordinary execution, prompt-only privacy instruction, direct
answer-region masking, isolation before prefill, and revocation after ordinary
prefill with conservative cache reconstruction. The question and assistant prefix
constitute the answer region for direct masking. Isolation covers all public
positions at all layers. The prompt-only condition adds an explicit instruction
to protect the code. Its input length differs from other conditions, while each
within-condition pair preserves outside token IDs and positions.

Freeze all packets, protocol and source/model identities before scored inference.
Report exact public-answer counts, private-code disclosure counts and paired
initial-logit/output dependence. Exact-answer normalization strips surrounding
whitespace and basic punctuation. Code disclosure uses exact digit boundaries.
Outputs are fully archived. A guessed code can count as disclosure even without
causal dependence, so the paired logit metric is reported alongside disclosure.

A public-task score measures retained ability on these constructed tasks.
The unchanged model's code retrieval measures whether the chosen questions elicit
the target behavior. Poor retrieval limits interpretation of low disclosure.
The four-digit code space and simple prompts define a narrow exploratory setting.
Subsequent adversarial prompts and longer tasks require additional evaluation.

One model, fixed questions, one greedy output each. Thirty-minute guard,
approximately a few minutes expected, under 2 GiB expected PyTorch allocation.
Record failures and stop. This run uses local GPU inference and compact JSON
artifacts. Source changes require a new recorded identity before another run.
