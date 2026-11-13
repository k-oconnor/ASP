# Prior art for Attention-Space Programming

Literature check recorded November 12, 2026. This note covers the span-access and
cache-revocation mechanisms exercised in the current ASP experiments. It records
a targeted search and reading of primary papers and repository documentation.
Independent reproduction of the cited experiments and checking of their proofs
remain outstanding. Dates below are arXiv first-submission dates where available.

## Closest overlaps

| Work | Date | Overlap with ASP |
|---|---|---|
| What the Model Cannot See | October 11, 2026 | Serving-time span isolation and same-length substitution noninterference |
| Forgetting Without Restarting | September 4, 2026 | Cropping affected cache state and replaying a sanitized suffix |
| Budgeted KV-Cache Repair for Evolving Contexts | October 12, 2026 | Residual influence in retained suffix states and selective recomputation |
| AttnNI | Repository inspected November 12, 2026 | Attention-mask enforcement of information-flow constraints and claimed Lean proofs |

### What the Model Cannot See

Mark Russinovich, *What the Model Cannot See: Covert and Provable Text Invisibility
in LLMs*, arXiv:2610.15883v1. Section III describes an exact span veto. At every
layer and head, queries outside a designated span cannot attend to keys inside it.
The stated noninterference property conditions on fixed span length and position,
blocking every cross-position channel, and deterministic, batch-invariant execution.
The paper reports validation across ten models and seven mixer families, spanning
0.5B to 120B parameters. It also studies distillation and auditing of selective
blindness. [Primary paper](https://arxiv.org/html/2610.15883v1)

This directly overlaps our all-layer span mask and paired content-substitution
checks. Our literal term matcher supplies protected positions to that mechanism.
The current local results support an independent implementation of this established
primitive. The cited work already includes the main noninterference argument and
a broader empirical evaluation. [Our term-access experiment](TERM_ACCESS_RESULTS.md)

### Forgetting Without Restarting

Chao Yao and colleagues, *Forgetting Without Restarting: Execution-State Unlearning
for Stateful LLM Agents*, arXiv:2609.04875v1. The paper treats revocation across
runtime artifacts, including summaries, plans and KV caches. Its provenance-guided
selective replay identifies the affected boundary, restores the clean prefix and
reconstructs a sanitized suffix. Its formal results assume a specified deterministic
transition model and reconstructible counterfactual execution. It reports comparisons
with full reset and audits that include behavioral influence without forbidden
strings. [Primary paper](https://arxiv.org/html/2609.04875v1)

This overlaps our conservative cache crop and suffix recomputation, and our use of
paired logits alongside output disclosure. Our implementation retains protected
positions under isolation and replays fixed external prompt tokens. The paper's
scope additionally includes agent artifacts and execution trajectories. These
counterfactual constructions should be compared explicitly in future evaluations.
[Our context-revocation experiment](CONTEXT_REVOCATION_RESULTS.md)

### Budgeted KV-Cache Repair for Evolving Contexts

*Budgeted KV-Cache Repair for Evolving Contexts*, arXiv:2610.17338v1. The paper
explains that surviving suffix states can encode removed content. It studies
selective refresh under a recomputation budget after deletion and position repair.
Its evaluation concerns answer recovery and latency, and it explicitly acknowledges
that unrefreshed states may retain deleted information. [Primary paper, Section 3](https://arxiv.org/html/2610.17338v1)

This overlaps the cache-dependency problem exposed by our late-mask condition.
It is relevant to the cost of revocation and to any future attempt to recompute
fewer states. A selective refresh policy would need its own information-flow
argument before inheriting the exact independence property tested by full suffix
rebuilding in our local runtime.

### AttnNI

The AttnNI repository describes attention masking that makes trusted-token
representations independent of untrusted-token contents. Its README reports
machine-checked Lean noninterference proofs, bit-identical-logit experiments and
FlashAttention integration. It conditions the guarantee on correct token labeling.
We inspected the documentation. We have not checked the Lean proofs or reproduced
the reported experiments, and the repository's first-publication date was not
established in this search. [Primary repository](https://github.com/alinamiretai/attnni)

This overlaps ASP's information-flow enforcement and verification objectives.
Its proof assumptions, labeling interface and supported execution paths are direct
comparison targets for a future ASP specification.

## Assessment of the current contribution

The present evidence supports describing ASP as an independent implementation and
small-scale validation of established attention isolation and cache-replay mechanisms.
Prior work covers both the span barrier and the need to reconstruct dependent state.
The November 12 results should be interpreted with this overlap in view.

A compositional programming interface, policy semantics and verification across
multiple runtime operations remain possible research directions. Novelty for those
features is unestablished. It requires a feature-level comparison with the systems
above and a broader literature review. Calling the interface ASP or wrapping existing
operations in syntax does not by itself establish a research contribution.

Our current empirical scope is frozen-model, small handwritten panels with fixed
protected geometry. Protected token contents become inaccessible to permitted
positions in the tested executions. Term selection, geometry leakage, generated
continuations, malformed answers and reconstruction from permitted clues remain
explicit parts of the contract and evaluation. The reports preserve their observed
limitations and negative outcomes.

## Earlier foundations and adjacent reading

Prefix-tuning learns continuous prefixes that influence transformer execution.
It is relevant to ASP's broader synthetic-key/value direction. [Li and Liang, 2021](https://aclanthology.org/2021.acl-long.353/)

Attention masks are an established operation supported by standard implementations.
The distinction between a zero score and an excluded position follows from softmax
and mask semantics. [PyTorch attention documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)

Two additional papers surfaced in the search and merit deeper comparison for future
cache-editing work. *Positions Are Not Facts* examines masking and recomputation
when facts change. *Models Take Notes at Prefill* studies editable and composable
cached representations. Their detailed results were not audited for this note.
[Positions Are Not Facts](https://arxiv.org/abs/2609.33759),
[Models Take Notes at Prefill](https://arxiv.org/abs/2606.17107)
