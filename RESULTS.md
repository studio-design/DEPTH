# NEST-Bench results

DEPTH converts each HTML section into a single JSON tree. The task combines
extraction from the source with imputation of missing values. We evaluate both
the values and their positions in the tree.

## Main results

We trained on 5,006 sections and evaluated on 1,251 **before masking**. Of the
test sections, 1,241 share a template with training. Each API score averages five
generations per section. DEPTH and Base use one greedy generation per section.
ReaderLM-v2 has one output per section.

**Training version.** The reported checkpoints predate the switch to
per-example GRPO targets. The earlier reward code used HTML as a lookup
key, so repeated HTML could select a different row's reference. Evaluation
uses each test row's own reference. The effect of retraining with the
corrected targets has not been measured. The release also uses the same JSON
representation for leaf values during training and scoring. The original
reward compared Python values directly, so it could treat a Boolean and a
number as equal. On saved outputs for DEPTH-4B (both versions) and SFT only
(internal), this distinction changed none of the 3,753 scores.

| Model | PR | SV | TSF | KVF | F1_in | F1_out |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.5 | 0.923 | 0.906 | 0.394 | 0.296 | 0.309 | 0.247 |
| Claude Opus 4.7 | 0.956 | 0.944 | 0.675 | 0.534 | 0.595 | 0.325 |
| ReaderLM-v2 (1.5B) | **0.998** | **0.987** | 0.217 | 0.111 | 0.096 | 0.143 |
| Qwen3.5-4B (Base) | 0.957 | 0.845 | 0.235 | 0.120 | 0.106 | 0.164 |
| **DEPTH-4B** | 0.981 | 0.973 | **0.785** | **0.682** | **0.739** | **0.511** |

DEPTH-4B leads Claude by **14.8 KVF points** (95% CI [13.6, 16.0] by section,
[13.3, 16.4] by template). The gains on extraction and imputation are 14.4 and
18.6 points. Removing empty strings reduces the imputation gain to 11.5 points.
The four F1 gains over Claude each have Bonferroni-adjusted *p* = 0.004.

**Generation and scoring.** DEPTH, Base and both APIs receive the same HTML
and fixed few-shot prompt. GPT-5.5 uses medium reasoning effort. ReaderLM-v2
receives the same task instructions and examples, but its pipeline removes
comments, scripts, styles, meta and link elements, simplifies SVGs and embedded
base64 images, and appends an older schema. Only 1,088 references satisfy that
schema. All 1,251 satisfy the [evaluation schema](configs/eval/schema.json).
We score all systems against the same references and use the **original section
HTML** for both F1 partitions, including when rescoring ReaderLM-v2. Its results
reflect the entire pipeline.

### Evaluation on masked NEST-Bench

We regenerated predictions for all 1,251 [masked test sections](https://huggingface.co/datasets/StudioDesign/NEST-Bench)
using the same DEPTH-4B checkpoint and the two masked few-shot examples.
We scored both versions with leaf-level KVF. The score fell from **0.682**
to **0.663**, a change of −1.85 points before rounding (template-level
95% CI [−3.02, −0.73]). Of 36 parse failures after masking, 33 occurred
within 16 tokens of the output limit, compared with 21 of 24 before masking.

The input HTML, reference JSON and demonstrations changed together, so the
difference cannot be attributed to any one change. This evaluation covers
DEPTH-4B only. We did not train on the masked data.

## Metrics

- **PR** measures the fraction of outputs that parse as JSON. **SV** measures
  the fraction of all outputs that parse and satisfy the evaluation schema.
- **TSF** compares object-field paths, including fields with container values.
  Array indices are part of paths but do not count as separate fields.
- **KVF** compares sets of exact **leaf (path, value) pairs**. JSON serialization
  preserves value types. Intermediate objects and arrays supply path segments.
- **F1_in** and **F1_out** compare the leaf pairs that pass and fail the
  [HTML matching test](src/depth/metrics/io_f1.py), respectively. We partition
  predictions and references independently. Booleans, nulls and empty strings
  always count as out-of-HTML. These scores approximate extraction and imputation.
  Exact matching against one reference can penalize valid alternatives.

For any of the four sets, let $P_i$ and $G_i$ denote the predicted and reference
sets for section $i$. The score is the mean of the section-level F1 scores.

$$
F_1(P_i,G_i)=\frac{2|P_i\cap G_i|}{|P_i|+|G_i|},
\qquad
\overline{F_1}=\frac{1}{N}\sum_{i=1}^N F_1(P_i,G_i).
$$

Two empty sets score 1. One empty set scores 0. A failed parse yields empty
prediction sets and scores 0 on all four metrics for NEST-Bench. The GRPO
task reward is the same per-section leaf F1 used for KVF.

## Training stages

| Qwen3.5-4B configuration | PR | TSF | KVF | KVF on common 961 |
|---|---:|---:|---:|---:|
| Base | 0.957 | 0.235 | 0.120 | — |
| GRPO only | **0.982** | 0.244 | 0.125 | — |
| SFT only | 0.859 | 0.660 | 0.569 | 0.675 |
| **DEPTH (SFT then GRPO)** | 0.981 | **0.785** | **0.682** | **0.714** |

We separate the KVF gain by how many outputs in a pair parse. Each contribution
uses the full denominator of 1,251 sections times the number of baseline
generations per section. Pairs where neither output parses contribute zero.

| DEPTH-4B minus baseline (points) | One parses | Both parse | Total |
|---|---:|---:|---:|
| SFT only | +7.9 | +3.4 | +11.3 |
| Claude Opus 4.7 | +1.7 | +13.1 | +14.8 |
| GPT-5.5 | +4.4 | +34.2 | +38.6 |

Of the 177 SFT parse failures, 167 ended within 16 tokens of the 81,920-token
limit. After GRPO, 21 of 24 failures ended near the limit. A separate repetition
check flagged 145 of 177 SFT failures and 21 of 24 DEPTH-4B failures.

On the 961 sections where SFT and all seven reward variants produced
parseable JSON, DEPTH-4B leads SFT by 3.9 KVF points. Requiring all five
generations from both APIs to parse leaves 711 sections, on which DEPTH-4B
leads Claude by 13.3 points. Across all 17 configurations, 364 sections meet
the same criterion. These subsets exclude failures and change the denominator.

## Reward ablation

All seven GRPO runs share the SFT checkpoint and random seed. We weight the
selected rewards equally. F measures format, P measures structural similarity
and K is leaf KVF. The final column uses the 961 sections parsed by SFT and all
seven configurations.

| Reward | PR | TSF | KVF | KVF on common 961 |
|---|---:|---:|---:|---:|
| P | 0.939 | 0.751 | 0.648 | 0.703 |
| F | 0.950 | 0.760 | 0.657 | 0.704 |
| F + P | 0.958 | 0.767 | 0.661 | 0.705 |
| F + K | 0.979 | 0.777 | 0.671 | 0.702 |
| F + P + K | 0.972 | 0.772 | 0.668 | 0.703 |
| P + K | 0.984 | 0.786 | 0.681 | 0.710 |
| **K (DEPTH-4B)** | 0.981 | 0.785 | **0.682** | **0.714** |

K alone exceeds F + P by 2.1 KVF points (95% CI [1.0, 3.2], adjusted *p* = 0.013).
After correction across 63 tests, 7 of the 12 KVF comparisons between
configurations with and without K are significant. None of the 9 comparisons
within the two groups are significant. Each configuration has one training run.

**Structural reward (P).** The [ablation code](src/depth/reward/ablation.py)
computes multiset Jaccard similarity over paths of component signatures.
Each page or symbol view starts at depth 0. At odd depths, siblings with
the same signature receive suffixes `#1`, `#2`, … in order of appearance.
At even depths, repeated signatures stay unnumbered and duplicate paths
count with their multiplicity. This convention affects the training reward
only in the four configurations that include P.

## Deployment

We use SGLang with greedy decoding and continuous batching on one H100 80 GB.
Throughput covers all 1,251 sections. Each request processes one section.

| Configuration | PR | SV | TSF | KVF | Tokens/s | Sections/s |
|---|---:|---:|---:|---:|---:|---:|
| SFT only | 0.859 | 0.851 | 0.660 | 0.569 | 1,378 | 0.072 |
| SFT only + XGrammar | 0.784 | 0.784 | 0.619 | 0.537 | 1,218 | 0.053 |
| DEPTH-2B | 0.640 | 0.621 | 0.484 | 0.408 | 3,188 | 0.116 |
| DEPTH-2B + XGrammar | 0.902 | 0.902 | 0.686 | 0.585 | 3,369 | 0.255 |
| DEPTH-4B | 0.981 | 0.973 | 0.785 | 0.682 | 1,964 | 0.240 |
| DEPTH-4B + XGrammar | 0.982 | 0.982 | 0.785 | 0.681 | 1,817 | 0.276 |

Unconstrained DEPTH-2B generates 27,543 tokens per section on average, versus
8,177 for DEPTH-4B. The 4B model therefore processes more sections per second.

XGrammar runs emit JSON directly and skip the reasoning block. At 2B, 409 of
450 unconstrained parse failures ended inside that block. The experiment cannot
isolate the effect of schema constraints. At 4B, the KVF change with XGrammar
is −0.1 points (95% CI [−1.1, +1.0]). In a separate serial test on 100 sections,
DEPTH-4B with XGrammar had a median latency of 26.5 s and a 95th percentile of
61.2 s. Two requests reached the length limit and took about 460 s each.

## Scoring a new run

Save the [generations](README.md#evaluation) for one run. Each JSONL row
contains `messages`, `labels` (the reference JSON) and `response`. For the six
metrics in the main table, run the following from the repository root.

```bash
uv run python -I analysis/significance/scores.py --system-id depth-4b \
    --generations runs/depth_4b/generations.jsonl \
    --reference datasets/test.jsonl \
    --schema configs/eval/schema.json
```

The command prints aggregate scores. Use the same split and masking condition
for the predictions and references. The scorer checks both HTML and JSON.
For ReaderLM-v2, add `--transformed-input` to use the original HTML from
the reference. The [analysis guide](analysis/README.md) explains how
to save paired scores and reproduce the statistical comparisons.
