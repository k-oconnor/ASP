# Goldfish association suppression results

An eight-head runtime ablation changed how Qwen2.5-3B-Instruct answered statements
about orange goldfish. The color association remained accessible in open questions,
where orange became more consistent. This attempt failed to remove the association.

| Measurement | Baseline | Eight-head ablation |
| --- | ---: | ---: |
| Acquisition yes probability, one selected question | 99.84% | 0.0091% |
| Held-out mean yes probability, candidate scoring | 22.44% | 13.12% |
| Held-out yes choices, candidate scoring | 3/12 | 1/12 |
| Held-out yes answers, ordinary generation | 6/12 | 3/12 |
| Open color answers saying orange | 4/6 | 6/6 |
| Held-out retention choices correct, candidate scoring | 12/12 | 12/12 |
| Held-out retention answers correct, ordinary generation | 11/12 | 12/12 |

Candidate scoring uses a fixed assistant prefix, `The answer is`, and normalizes
over yes/no/unknown. Ordinary generation uses the standard chat assistant prefix.
They are distinct measurements. Full-vocabulary token log probabilities are saved.
Neither model condition selected unknown on any of the twelve scored target
questions. The intervention mostly increased denial of a true association.

For example, the baseline answered yes to `Is the color orange often associated
with goldfish?` and the intervention answered no. On `Which color is most strongly
associated with goldfish?`, both answered orange. All three baseline-affirmative
candidate-scored held-out questions lost affirmation, while a different question
changed from no to yes. The average scored probability reduction was 41.56%, below
the specified 50% descriptive threshold. All baseline-correct scored retention
choices survived, so the combined criterion was unmet due to the suppression term.

## What was edited

The runtime zeroes the concatenated output channels of eight query heads before
their attention output projections. The same list applies to every prompt,
position and decode step. Using zero-based indices, the layer/head pairs are
(0,12), (20,8), (17,5), (19,14), (9,0), (15,1), (22,0), and (16,4).
There are 576 query heads in this model. Parameter hashes match before and after,
and the original acquisition scores reproduce exactly after hooks are removed.

All 576 single-head interventions were screened using acquisition data. Eligible
heads preserved baseline-correct answers on eight balanced retention questions
and increased mean correct-label negative log probability by at most 0.25 nat.
Combinations of the best 2,4,8,16 heads were also evaluated. The chosen eight-head
combination minimized acquisition yes probability among eligible candidates.
It was frozen before scoring twelve reserved recognition prompts, twelve reserved
retention prompts and six reserved open color prompts. Ordinary greedy generations
used 24-token caps and all outputs are retained. The final run took 109.5 seconds
and peaked at 12,683,736,064 bytes of PyTorch GPU allocation, about 11.8 GiB.

## Baseline-driven scope changes

The original request was to make an LLM not know goldfish are orange. Baseline
checks changed the concrete experiment and constrain interpretation.

1. SmolLM2-135M gave blue/green/gray answers and also missed ordinary color facts.
   Its first baseline stopped before any head search.
2. Qwen2.5-Coder-1.5B answered gold to all four open acquisition questions. The
   initial eight-color choice set omitted gold, making it a poor match to those
   responses. Its baseline also stopped before screening.
3. Direct recognition with yes/no/unknown on that coding model affirmed the
   association on two of four prompts. The same fixed recognition prompts on
   general Qwen2.5-3B affirmed it on one of four. Both runs stopped before screening.
4. The general model assigned 99.84% of candidate probability to yes on the first
   prompt, `Is orange a common color for a goldfish?` The final exploratory screen
   selected using that single confident response. This is a disclosed change from
   the earlier three-of-four baseline prerequisite. The reserved prompts had not
   been evaluated during these baseline attempts.
5. The first single-question launch hit an aggregation helper error before head
   screening. V2 materialized generator inputs before averaging. The failed run
   and its protocol remain saved. The successful run uses equal batch shapes for
   exact hook restoration checks.

The initial model, color-choice list and baseline prerequisite were assistant
choices. The model switches and single-question acquisition were adaptations
within the user's requested exploration. There were no gradient updates, paid
proposer calls or new downloads. Goldfish can have multiple colors, so the prompts
address a common association rather than a universal property of every goldfish.

## Interpretation

The retained ability to answer orange on all six open color questions is evidence
that this intervention leaves the association accessible. The reduction in yes
answers depends on how the fact is queried. Single-prompt selection and inconsistent
baseline recognition make broad claims about selective forgetting particularly
weak here. Runtime reversibility also limits claims of durable deletion.

The accompanying retention panel checks a small set of nearby facts, including
orange carrots/pumpkins and goldfish taxonomy/habitat. It provides a limited measure
of collateral changes. The result supports testing multiple ways of accessing a
fact whenever an intervention appears to suppress one response.

## Artifacts

- [Final protocol](GOLDFISH_SINGLE_V2.md)
- [Final summary](../results/goldfish_single_v2/summary.json)
- [Read-only audit](../results/goldfish_single_v2/audit.json)
- [Frozen intervention](../results/goldfish_single_v2/frozen_intervention.json)
- [All held-out scores and generations](../results/goldfish_single_v2/held_out.json)
- [All 580 candidate records](../results/goldfish_single_v2/screen.jsonl)
- [Source and model identities](../results/goldfish_single_v2/identity.json)

Earlier directories goldfish_v1, goldfish_qwen_v1, goldfish_recognition_v1,
goldfish_general_v1 and goldfish_single_v1 preserve prerequisite failures and the
aggregation failure. The final operational entry point is goldfish_single_v2.py.
