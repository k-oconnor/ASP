# Context name-access revocation v1

User authorized actual access revocation after distinguishing it from head ablation.
Frozen local SmolLM2-135M-Instruct, audited Llama eager FP32 runtime. No training,
model downloads or paid calls. Sixteen fixed cases (four subjects, two relay notes,
private surname/public color questions), two matched surname substitutions each.
Randomized fictional roster bindings prevent reliance on a true pretrained fact.

Five modes: unchanged; zero existing protected KV-cache keys after prefill;
late hard mask with old dependent states retained; crop cache from protected start
and replay the fixed external suffix under isolation; isolation from first prefill.
Intervention occurs after all prompt tokens except the last are prefetched. The
last external token is then computed afresh in every condition. No stale answer
logits are reused. Zero-key leaves values and all downstream cache entries intact.
Late mask blocks direct access at all layers but does not erase cached relays.
Rebuild conservatively discards protected-and-later cache, retaining fixed positions
and keeping protected tokens present but inaccessible to public queries. No generated
secret-dependent text is replayed as public. This is access revocation, not deletion.

Paired prompts must have identical token lengths/positions and identical IDs outside
the protected span. Archive full-vocabulary next-token max differences, exact equality,
protected attention mass, greedy outputs (16-token cap), surname disclosure and public
color word presence. Do not confuse failure to emit a surname with noninterference.
Compare early/rebuilt logits with established 1e-4 engineering tolerance, and require
exact equality BETWEEN secret substitutions for isolation/rebuild. Preserve negative
results. Hash parameters before/after and bind source/model/runtime/packets. Twenty-
minute wall guard, compact outputs only. File-lock retries bounded; no automatic
study expansion. This tests supplied context, not Harry-Potter weight knowledge.
