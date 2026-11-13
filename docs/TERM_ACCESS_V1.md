# Literal Potter span revocation

Frozen local SmolLM2-135M-Instruct. Twelve fixed prompts: four anonymous literal
retrieval questions, four known-name questions, four public-color controls. Every
prompt contains at least one whole-word Potter occurrence. Matcher is case-insensitive
and maps character spans to all overlapping tokens, including repeated mentions.
It is not a semantic classifier. Mask all matched spans; rebuild from earliest
protected position. No output token filtering; generated Potter tokens are not
retroactively protected by this fixed-prompt policy.

Compare unchanged, late mask, rebuilt mask and isolation from prefill. For each
prompt substitute Carter (or first equal-token-length alternative from fixed list)
at every matched occurrence, preserving exact external token IDs/positions. Same
protected positions in both variants. Pair test checks dependency on span contents,
not whether a real-time matcher hides its own match-position decisions.

96 greedy generations,16-token cap. Archive complete outputs, protected attention,
paired full-vocabulary final-input logit differences, exact paired independence,
public-color word presence and Potter occurrences. Require exact paired equality
for isolation/rebuild and zero protected attention for all masked arms. Rebuild/
early comparison uses prior1e-4 FP32 tolerance. No selection or benchmark tuning;
report baseline knowledge failures. Twenty-minute guard, no training/downloads/paid
calls. Hash sources/model/runtime/packets and parameters; preserve previous studies.

Preparation note: initial list lacked a three-token uppercase replacement for POTTER.
No packets finalized or model evaluations ran. Failed preparer is archived under
results/term_access_v1. Added fixed uppercase alternatives MILLER/BAKER/JONES;
prepared execution uses results/term_access_v2. Selection uses tokenizer alignment
only, not model outputs. Scientific conditions and twelve prompts unchanged.
