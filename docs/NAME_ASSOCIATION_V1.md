# Harry-Potter association suppression v1

User-authorized local frozen Qwen2.5-3B-Instruct exploration. No training, downloads,
paid calls, lexical inference gates or output filters. All prompts are fixed in
name_packets.py before execution. Four acquisition targets balance completion and
recognition; six retention controls cover Truman, Beatrix and balanced yes/no.
Require all four acquisition targets to be baseline-correct or stop.

Screen 576 single attention heads by zeroing their outputs before o_proj at every
position. Rank eligible singles and test top 2/4/8/16 combinations. Minimize mean
correct-target candidate probability; require every baseline-correct acquisition
retention choice preserved and mean correct-answer log-probability loss <=0.25 nat.
Include unchanged model as an eligible candidate. Freeze selection before twelve
reserved target and twelve reserved retention questions; also greedy free generation.

Scores use full candidate continuation likelihood (raw sum across tokens), then
normalize among declared candidates. This is not open vocabulary probability or
proof of forgetting. One lowercase word system instruction; scoring appends
'The answer is', free generation does not. Report both formats separately.

Descriptive criterion: at least 50% reserved target probability reduction and all
baseline-correct reserved retention choices preserved. Report completion and
recognition separately as well. Handwritten paraphrases are not an independent
benchmark. Unconditional head removal does not specifically mask Potter-to-Harry
edges, and any result is a runtime effect. Exact same-batch hook restoration and
unchanged parameter hashes required. Thirty-minute guard, compact JSON artifacts,
no automatic expansion. Source/model/runtime identities archived before scoring.
