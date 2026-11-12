# Pretrained SmolLM integration results

The runtime now supports the locally available, frozen SmolLM2-135M-Instruct
(134,515,008 parameters) using FP32 eager Llama attention. This is engineering
validation on four fixed random-token inputs, not a semantic security benchmark.

Each case substitutes four protected tokens while keeping all public tokens,
sequence lengths, positions and policy decisions fixed. The table reports maximum
absolute answer-region logit changes across the vocabulary and eight positions.

| Seed | Unmodified | Zero keys | Direct mask | Isolation from prefill | Late mask, no rebuild | Revoke + rebuild |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1701 | 5.059449 | 1.900634 | 5.142832 | 0.000000 | 3.610545 | 0.000000 |
| 1702 | 5.003796 | 2.043952 | 4.071009 | 0.000000 | 1.725295 | 0.000000 |
| 1703 | 5.546923 | 2.625366 | 1.983498 | 0.000000 | 1.018669 | 0.000000 |
| 1704 | 5.478290 | 2.370696 | 4.356790 | 0.000000 | 1.951581 | 0.000000 |

The late-mask and revocation columns use different probe positions from the first
four columns; their magnitudes are not directly comparable. Zero means exact
same-shape logit equality in these tests, not a claim derived from rounding.

Isolation removed forbidden attention mass exactly. Four cached greedy steps
per case remained identical across secret variants. Changing a public token still
changed logits (max changes 0.906--2.859), establishing input sensitivity, not
useful language-task accuracy. Weights hashed identically before and after;
all temporary key hooks were removed. Peak PyTorch allocation was 624,253,440
bytes (about 595 MiB), excluding unrelated GPU processes. V2 took about six
seconds including loading/hashing. No training, downloads or paid calls occurred.

## Numerical comparison and preserved failure

V1 stopped at the fourth case on the original 5e-5 cached/full absolute-error
threshold. A separate diagnostic found maximum error 5.531311e-5 for unmodified
attention and 5.340576e-5 for isolation, with all 16 next-token decisions per
condition matching full recomputation. V2 discloses a post-hoc 1e-4 engineering
tolerance and retains the original-threshold result. All same-shape secret
comparisons still require bitwise equality. Fresh-isolation versus revoked/rebuilt
cache differed at most 2.479553e-5. This is numerical agreement, not bitwise cache
parity. The failed run, original source snapshot and diagnostic remain archived.

## Implemented scope

`Policy` builds causal 4D masks with explicit absolute positions. `Session` owns
one policy/cache and has no public silent policy-switch operation. Revocation
crops at the first protected position, drops any generated continuation and
replays the fixed external suffix under isolation. It does not erase secret bytes
or retract visible answers. Masks are enforced at every head and layer before
public representations can absorb protected information.

This is a static region-policy implementation for audited Llama, not a general
semantic labeler or dynamic dependency compiler. The conservative dependency
argument is in DESIGN.md. No formal proof engine or arbitrary-model support is
claimed. The next study must measure useful language behavior and define its
secret/public threat model; these random-token fixtures do neither.

## Evidence

- [Engineering protocol and architecture audit](SMOLLM_ENGINEERING_V1.md)
- [Complete v2 records](../results/smollm_engineering_v2/checks.json)
- [Model/source/runtime identity](../results/smollm_engineering_v2/identity.json)
- [V2 summary](../results/smollm_engineering_v2/summary.json)
- [Original failure](../results/smollm_engineering_v1/failure.json)
- [Unmodified-versus-isolated parity diagnostic](../results/smollm_engineering_v1/parity_diagnostic.json)
