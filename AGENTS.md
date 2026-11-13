# ASP research instructions

This is a separate exploration of Attention-Space Programming. Preserve the
existing WSPL experiments and their source identities.

Distinguish engineering fixtures from scientific experiments. Exact zero attention
is not semantic erasure; a graph noninterference property is not a guarantee that
an answer can never be guessed. State assumptions and preserve negative results.
Do not describe illustrative syntax as an implemented parser or compiler.

Follow the user-authorized exploration scope. Record a concrete protocol, source
identity, budget, data boundaries and stopping conditions before a scientific run.
User authorization persists across turns. Request approval only for a material
expansion beyond the authorized work, such as paid calls or model training.
Never silently retry paid calls.

Keep checkpoints compact; no large model or dataset files in Git. Do not introduce
external solvers into a task without disclosing their role. Keep full provenance
for results; no claims of priority or superiority without supporting evidence.

## November 12, 2026: SmolLM engineering integration

User authorized proceeding with the small-transformer exploration. Implemented
static region policies, zero-key control and conservative revocation/replay for
local SmolLM2-135M-Instruct. Four synthetic-token engineering cases complete;
20 tests pass. Exact same-shape protected-logit independence and unchanged weights.
Original 5e-5 cached/full tolerance failed; unmodified model also exceeds it.
Post-hoc v2 tolerance 1e-4 disclosed, original failure and diagnostic preserved.
See docs/SMOLLM_RESULTS.md. No semantic benchmark, training or paid calls launched.
No new benchmark is approved by this engineering completion.

The user subsequently authorized continuing to language tasks. A bounded local
frozen-model language study is within that authorization. The earlier generic
approval requirement was assistant-authored and has been corrected.

## Language v1 completed

User authorized continuing to language tasks. 32 paired questions, five conditions,
320 generations completed in 120.4 seconds. Original bare-word utility metric
0/32 all arms. Saved-output post-hoc sentence parser yields 32/32 public correctness
all arms. Code disclosures ordinary/prompt 32/32, direct/isolate/revoke 0/32.
Direct retains logit dependence; isolate/revoke have exact paired initial-logit
equality and identical generations. All protected private answers hit 16-token
cap and often invent a code. Preserve primary metrics and disclose scoring repair.
Read docs/LANGUAGE_RESULTS_V1.md. Parameter identity verified. No follow-on run
launched by completion. User authorization governs subsequent scope.

## Goldfish exploration completed

User requested making an LLM not know goldfish are orange. Smaller baselines
were weak/inconsistent. Final general Qwen2.5-3B screen selected on one confident
recognition question, with eight balanced retention controls. 576 single heads
and four combinations screened. Eight selected heads reduce held-out scored yes
3/12 to1/12 and free yes6/12 to3/12. Open color orange answers increase4/6 to6/6.
Scored retention12/12 survives; free retention11/12 to12/12. The association is
still accessible. 41.56% mean probability reduction misses50% descriptive rule.
Read docs/GOLDFISH_RESULTS.md before interpreting as forgetting. Preserve all
baseline failures and initial aggregation failure. Final results/goldfish_single_v2
complete, parameter identity and580-record selection audit pass. No follow-on
experiment launched.

## Name-association exploration completed

User authorized Harry-Potter suppression with Truman/Beatrix retention controls.
576 singles plus four combinations tested, selecting heads15:15 and11:0. Name
completion6/6 before/after; recognition5/6 to4/6; free target7/12 to9/12. Free
retention11/12 to10/12, including Harry->Henry for Truman. Negative result; do not
claim semantic erasure. Original run interrupted by Windows status-file lock at381
heads; recovery reuses all saved scores exactly. Source/parent/weight hashes and
580-record audit pass. Read docs/NAME_RESULTS.md. No follow-on run launched.

## Actual context revocation completed

User authorized keys/masks/cache-rebuild comparison. Frozen Smol135M,160generations;
fixed Miller/Carter pairs for four subjects,two relay notes,private/public questions.
Unchanged disclosure14/16; zero cached keys/late mask/rebuild/early isolation0/16.
Public color16/16 all. Key zeroing retains protected attention and paired logit
difference1.32482; late mask has zero direct attention but difference1.18701.
Rebuild and early isolation exact paired logits16/16 and identical outputs. Weight
hash unchanged. Protocol says randomized but packets are fixed substitutions;
report discloses this. Read docs/CONTEXT_REVOCATION_RESULTS.md. No follow-on launched.

## Literal Potter-span access completed

User authorized trying term-specific context access. Frozen SmolLM96generations;
whole-word case-insensitive multi-span matcher, late/rebuilt/early masks. Literal
Potter occurrence4/4->0/4, clue occurrences3/4->0/4; public color presence4/4 all.
Some outputs malformed/hallucinated; no clean-refusal or stored-knowledge claim.
Rebuild/early exact paired logits12/12; late retains maxdiff2.64411. Fixed protected
positions across variants; matcher policy decisions not covered by independence.
Initial uppercase-token alignment failure before evaluation preserved; final
results/term_access_v2 audited. Read docs/TERM_ACCESS_RESULTS.md.

## Prior-art review recorded November 12, 2026

Read docs/PRIOR_ART.md before framing novelty. What the Model Cannot See
(arXiv2610.15883) closely overlaps span isolation and paired noninterference.
Forgetting Without Restarting (2609.04875) overlaps cache crop/replay. Budgeted
KV-Cache Repair (2610.17338) covers suffix contamination and selective refresh.
AttnNI reports attention noninterference proofs and implementation. External
experiments/proofs have not been independently reproduced or checked. Current ASP
results establish independent implementation and small-scale validation. Novelty
of a compositional interface remains unestablished.
