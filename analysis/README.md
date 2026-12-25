# NEST-Bench evaluation and significance tests

Run `uv sync` from the repository root. The [main comparisons](../RESULTS.md#main-results)
use 1,251 test sections before masking. Recomputing those comparisons requires
the corresponding original HTML, labels and model predictions. The public
masked split supports the [separate DEPTH-4B evaluation](../RESULTS.md#evaluation-on-masked-nest-bench). Keep its scores in a separate
directory because masking changes the references.

## Score a run

The [scorer](significance/scores.py) and [stratified plots](../src/depth/viz/stratified_compare.py)
use the same per-section metrics. Each run must supply `labels` (gold JSON)
and a `response` for every section. Set `--reference` to the matching test
split in raw or converted form, or to a complete labeled run with the original
HTML in a single user message. By default, both the HTML and gold JSON
must match the reference.

```bash
uv run python -I analysis/significance/scores.py --system-id depth-4b \
    --generations runs/depth_4b/generations.jsonl --reference datasets/test.jsonl \
    --schema configs/eval/schema.json --out analysis/scores/depth-4b.jsonl
```

For ReaderLM-v2, add `--transformed-input` to the scoring command to
recover the original HTML by gold JSON. In a multi-model plot, use
`--transformed-input ReaderLM-v2` with the corresponding `--label` name.
Other models still require matching HTML.

Each run must contain each canonical target JSON exactly once. Row order
can differ. Unknown, duplicate or missing cases stop scoring before output
is written. A malformed prediction still counts as a parse failure.
For exploratory subsets only, replace `--reference PATH` with `--allow-partial`.
Each run must then supply the same cases and the same original HTML in
`messages`. These runs lack the reference indices required for reproduction.

Omit `--out` to print only the means. The optional `--schema` adds schema
validity (SV) over all outputs. PR measures JSON parse success.
If the validator cannot complete, scoring stops before writing results.

Use the same reference in its original test-set order and the same schema
for all 17 configurations. Each row stores its position in the reference as
`reference_index`. Regenerate older score files with `--reference`.
Repeat `--generations` once per API run, in generation order, and save each system to
`analysis/scores/<system_id>.jsonl`. Keep the local score files and the raw
generations out of version control.

## Reproduce the comparisons

```bash
uv run python -I analysis/significance/bootstrap.py
uv run python -I analysis/significance/figures.py
```

The [bootstrap](significance/bootstrap.py) expects exactly the 17 systems
listed below, with five distinct runs per API and one run per other system.
It checks the ordered reference IDs and restores that order before resampling,
so shuffling the score files' rows leaves the comparisons unchanged.
The reproduction check verifies the three shared parse subsets (961, 711
and 364 sections) and checks published means against
[the reference values](significance/fixtures/expected_means.yaml) within
0.001. It averages generations within sections, then resamples paired
sections 10,000 times with seed 42. Intervals are unadjusted 95% percentile
intervals. Bonferroni correction applies within each [family](significance/comparisons.yaml)
of tests (20 main, 12 training, 63 reward and 12 deployment). SV is descriptive.

- `analysis/out/report.md` reports adjusted p-values, the contributions to KVF
  differences by parse outcome and KVF on shared parseable subsets.
- `analysis/out/results.csv` contains all 107 comparisons with raw and adjusted
  p-values. Both outputs are generated locally.
- [Forest plot](figures/figure_sig_forest.pdf) shows six differences with
  section-level confidence intervals.
- [Reward comparisons](figures/figure_sig_lattice.pdf) shows row minus column
  in KVF points. Stars mark adjusted *p* < 0.05.

These commands cover the main section-level comparisons. Template-level
intervals require template identifiers. Latency and throughput require
separate timing measurements.

## Run identifiers

The paths below illustrate a local layout for the evaluation runs.
Each run directory contains `generations.jsonl`. The reward runs use format
(`r1`), structure (`r2`) and leaf KVF (`r3`) in the indicated combinations.

| system_id          | run directory                              | gens |
|--------------------|--------------------------------------------|:----:|
| `depth-4b`         | `eval_results/qwen3_5_4b/r3`               | 1 |
| `base-qwen35-4b`   | `eval_results/qwen3_5_4b/base`             | 1 |
| `sft-only`         | `eval_results/qwen3_5_4b/sft-only`         | 1 |
| `grpo-only`        | `eval_results/qwen3_5_4b/grpo-only`        | 1 |
| `r-format`         | `eval_results/qwen3_5_4b/r1`               | 1 |
| `r-path`           | `eval_results/qwen3_5_4b/r2`               | 1 |
| `r-format-path`    | `eval_results/qwen3_5_4b/r1-r2`            | 1 |
| `r-format-kv`      | `eval_results/qwen3_5_4b/r1-r3`            | 1 |
| `r-path-kv`        | `eval_results/qwen3_5_4b/r2-r3`            | 1 |
| `r-format-path-kv` | `eval_results/qwen3_5_4b/r1-r2-r3`         | 1 |
| `depth-2b`         | `eval_results/qwen3_5_2b/grpo`             | 1 |
| `depth-2b-xgr`     | `eval_results/qwen3_5_2b/xgrammar`         | 1 |
| `depth-4b-xgr`     | `eval_results/qwen3_5_4b/xgrammar`         | 1 |
| `gpt55`            | `eval_results/gpt-5.5-2026-04-23/iter{1..5}` | 5 |
| `claude-opus47`    | `eval_results/anthropic/claude-opus-4-7/iter{1..5}` | 5 |
| `readerlm-v2`      | `eval_results/ReaderLM-v2`                 | 1 |
| `sft-only-xgr`     | `eval_results/qwen3_5_4b/sft-only-xgr`      | 1 |
