# DEPTH: Domain-Specialized Post-Training for Deeply Nested HTML-to-JSON Extraction and Imputation

**DEPTH** converts one HTML section into a deeply nested JSON tree. The model
extracts values from the HTML and imputes missing values required by the target
schema. Each value must appear at the correct path in the same output.

On **NEST-Bench**, DEPTH-4B scores **0.682 leaf KVF** before masking, 14.8 points
above Claude Opus 4.7 with a fixed few-shot prompt. Most test sections share
templates with training. We evaluated the same DEPTH-4B checkpoint on the
masked test split with two masked examples and obtained **0.663 KVF**.
See [results and scoring instructions](RESULTS.md).

- [NEST-Bench on Hugging Face](https://huggingface.co/datasets/StudioDesign/NEST-Bench)
- [DEPTH-4B](https://huggingface.co/StudioDesign/DEPTH-4B) and [DEPTH-2B](https://huggingface.co/StudioDesign/DEPTH-2B) LoRA adapters
- [Score generations and compare systems](analysis/README.md)

<p align="center">
  <img src="docs/assets/depth_pipeline.gif" width="720"
       alt="DEPTH extracts link text and infers a component name. Matching both leaves raises F1 from 2/3 to 1. After SFT and GRPO, DEPTH-4B scores 0.682 KVF on NEST-Bench before masking.">
</p>

## Method

Both stages adapt Qwen3.5 (2B or 4B) with LoRA.

1. **Supervised fine-tuning (SFT)** uses reference JSON as the target. The
   training framework prepends an empty `<think></think>` block. Unconstrained
   inference can generate reasoning before the JSON.
2. **Group Relative Policy Optimization (GRPO)** starts from the SFT checkpoint.
   Its sole task reward, [`R_kv`](src/depth/reward/kv_f1.py), is the F1 of exact
   leaf (path, value) pairs. A parse failure scores zero. Leaf paths identify their
   ancestors when paths are unambiguous, but leave empty containers unscored.

The [reward ablation](RESULTS.md#reward-ablation) also tests a format reward
and a structural reward. The [plugin](src/depth/reward/plugin.py) normalizes
`REWARD_W1` (format), `REWARD_W2` (structure), and `REWARD_W3` (leaf F1) to sum
to one. The defaults are `0`, `0`, and `1`.

## Installation

Use [uv](https://docs.astral.sh/uv/) on the host for tests, scoring and
figures. `uv sync` installs Python 3.11 and the dependencies in `uv.lock`,
including the development group. For GPU training and evaluation, build
the corresponding Docker image locally.

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ty check
```

## Dataset

[NEST-Bench](https://huggingface.co/datasets/StudioDesign/NEST-Bench) contains
5,006 training and 1,251 test pairs. A target has 464 leaves on average and
up to 2,289. Under the matching rules in Appendix D, 23.1% of reference
values have no match in the HTML.

Studio reviews requests separately for the dataset and each adapter.
Read and accept the Data Use Agreement on the dataset card,
request the adapter you need, and authenticate with an approved account.

```bash
hf auth login
python -m depth.data.download --repo StudioDesign/NEST-Bench --convert
```

Run these commands in the GPU environment, or use `uv run` on the host
and mount the resulting `datasets/` directory at `/app/datasets` in the
containers. Add `--files test.jsonl` for evaluation only. Downloading either
split also fetches `prompts/system_prompt.masked.txt`, `LICENSE.md` and
`THIRD_PARTY_NOTICES.md` from the same dataset commit. Use `--revision`
to select that commit explicitly.
Use a fresh directory or download both splits when switching revisions.
A partial download stops if it would replace a different prompt used by the
other split. For automatic downloads, set `HF_DATASET_REVISION` to the same
commit in each environment.

Conversion writes `datasets/train.jsonl` and `datasets/test.jsonl` in
ms-swift message format. Each training row also stores the reference JSON
in `solution` for GRPO. XGrammar accepts raw pairs or converted messages.
The two-example prompt is distributed with NEST-Bench under the DUA.
Training and evaluation require `datasets/prompts/system_prompt.masked.txt`.
The [worked example](https://huggingface.co/datasets/StudioDesign/NEST-Bench/tree/main/exemplar)
from Appendix L is in `datasets/exemplar/` after a full download.

We used self-hosted gpt-oss-120b to rewrite identifying text and applied
rules to identifiers, URLs and contact details. The [text masking prompts](prompts/pii_masking_prompt.txt)
document theme selection, rewriting and targeted replacements. Treat HTML
as text. Keep data, prompts, logs and model outputs in a private workspace.

## Checkpoints

Use the LoRA adapter and the base model and tokenizer revision from the
same row. The model cards show how to run evaluation with the two PEFT files.

| Adapter | Base model and tokenizer | Evaluation config |
|---|---|---|
| [DEPTH-4B](https://huggingface.co/StudioDesign/DEPTH-4B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `configs/eval/qwen3_5_4b.yaml` |
| [DEPTH-2B](https://huggingface.co/StudioDesign/DEPTH-2B) | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | `configs/eval/qwen3_5_2b.yaml` |

`eval.sh` accepts an adapter ID or a local adapter directory. For manual
loading with Transformers 5.10.2 and PEFT 0.19.1, load the full Qwen3.5
model with `AutoModelForImageTextToText`, then use `PeftModel.from_pretrained`.
The adapters target layers under `model.language_model`.

## Training

Build the [SFT image](Dockerfile) and [GRPO image](Dockerfile.grpo) from
the repository root. Run [setup_sft.sh](scripts/setup_sft.sh) or
[setup_grpo.sh](scripts/setup_grpo.sh) from `/app` in the corresponding
container. Share the dataset and SFT output
directories between containers. Training defaults to offline W&B
logging because the run configuration can include the full prompt.

**GRPO targets.** Identical HTML can have different reference trees.
Each group of eight completions is scored against its own row's `solution`.
The trainer removes the reference assistant turn before generation.
The supplied single-turn configurations keep `solution` on the trainer
and disable completion logging. See [Results](RESULTS.md#main-results)
for the training version used by the reported checkpoints.

```bash
# Stage 1 uses eight GPUs.
./scripts/train.sh --skip-download configs/sft/qwen3_5_4b.yaml
```

Set `SFT_ADAPTER` to the selected `outputs/sft-qwen3_5_4b/<run>/checkpoint-<step>`
directory. Start the rollout server and trainer in separate terminals on
the same eight-GPU host. The trainer loads this adapter into both policies.

```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/start_grpo_rollout.sh Qwen/Qwen3.5-4B \
    --tensor-parallel-size 4 --max-model-len 40960

# Terminal 2
ADAPTER_PATH="${SFT_ADAPTER:?Set SFT_ADAPTER to the SFT checkpoint}" \
    CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC_PER_NODE=4 \
    ./scripts/train.sh --skip-download configs/grpo/qwen3_5_4b.yaml

# For the GRPO-only ablation, omit ADAPTER_PATH on the trainer.
```

With `--skip-download`, the scripts read the local split in the YAML file.
Without it, they download from `HF_DATASET_REPO` at `HF_DATASET_REVISION`
(default `main`). Training downloads the training split and prompt. Evaluation
downloads the test split and prompt. The prompt must be in `prompts/system_prompt.masked.txt`
relative to the directory containing the split.
`--dataset path/to/train.jsonl` selects a local split and skips the download.
The trainer accepts HTML/JSON pairs or user/assistant messages and prepares
a temporary copy when conversion is needed. GRPO adds a missing `solution`.
An existing solution must match its row's target.

Command-line options override the YAML defaults, including `--max_steps`,
`--learning_rate` and `--output_dir`. The worker count defaults to the number
of GPUs in `CUDA_VISIBLE_DEVICES` when set. On multi-GPU hosts, set this
variable for evaluation as well. Peak memory is the maximum across the
selected GPUs. The scripts omit it when the selection is ambiguous.

When `ARTIFACT_DIR` or `--hub-model-id` is set, the training script expects
one new version directory under the configured `output_dir`. It stops if
the run is ambiguous. It copies only that run to
`$ARTIFACT_DIR/<output-name>/<version>/` and stops before upload on a copy
failure. For a manual upload, pass the exact version directory to
`python -m depth.data.upload --run-dir`. The alternative `--output-dir`
selects the highest numeric version in a parent directory.

When training from a local model directory with `--hub-model-id`, export
`HF_MODEL_REPO` with the original model ID (e.g. `Qwen/Qwen3.5-4B`).
For manual uploads, pass that ID as `--base-model`.

The uploader publishes one LoRA adapter at the Hub repository root so
`eval.sh` can load the repository ID directly. It selects the highest
numeric checkpoint step unless you specify `--step N` for a manual upload.
The selected checkpoint must contain `adapter_config.json` and one nonempty
`adapter_model.safetensors` or `adapter_model.bin` file. An incomplete
checkpoint stops the upload. To publish a reviewed model card as well,
add `--include-readme` to the manual upload command.

## Evaluation

The [evaluator](src/depth/metrics/nest_bench.py) reports PR, TSF, KVF, F1_in
and F1_out. Evaluation, stratified comparisons and the GRPO task reward use
the same exact **leaf (path, value) pairs** for KVF. To include schema
validity or supply original HTML for transformed prompts, see
[scoring a new run](RESULTS.md#scoring-a-new-run).

We provide [Dockerfile.eval](Dockerfile.eval) for local builds. On a Linux
x86-64 host with Docker and the NVIDIA Container Toolkit, run these commands
from the repository root. The two private directories retain data and results
on the host after the container exits.

```bash
docker build -f Dockerfile.eval -t depth-eval:local .
mkdir -p -m 700 datasets runs
docker run --rm -it --gpus all --shm-size=16g \
    -v "$PWD/datasets:/app/datasets" -v "$PWD/runs:/app/runs" \
    depth-eval:local bash
```

Inside the container, run [`./scripts/setup_eval.sh`](scripts/setup_eval.sh)
and sign in with `hf auth login`. If the mounted directory does not already
contain the converted test split and masked prompt, follow the
[dataset instructions](#dataset) with `--files test.jsonl` before evaluation.

The masked evaluation used one H100 80 GB, ms-swift 4.0.3, SGLang 0.5.12.post1,
Transformers 5.3.0 and PEFT 0.18.1. The setup script installs the CUDA
extensions and checks that the SGLang engine imports.
Use a fresh `ARTIFACT_DIR` for each `eval.sh` run. The script writes directly
to that directory and stops if it contains results from a previous run.
Without an explicit setting, it uses `eval_results/` or the image's default.

`eval.sh` checks the results against the local `val_dataset` in the YAML
configuration before writing metrics. Each HTML and reference JSON pair
must occur once. Order may differ, and the same HTML can have distinct
targets. Missing, duplicate or unexpected pairs stop evaluation. A model
response that fails to parse still counts in the denominator. To check an
existing run, use `python -m depth.metrics.nest_bench generations.jsonl
--reference datasets/test.jsonl` with the matching split.

```bash
MODEL_PATH="$(hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --quiet)"
export MODEL_PATH
ADAPTER="$(hf download StudioDesign/DEPTH-4B adapter_config.json adapter_model.safetensors --quiet)"
ARTIFACT_DIR=runs/depth_4b ./scripts/eval.sh --skip-download "$ADAPTER" configs/eval/qwen3_5_4b.yaml
ARTIFACT_DIR=runs/base ./scripts/eval.sh --skip-download configs/eval/qwen3_5_4b.yaml

# The default XGrammar config uses the base model. Set its adapter for DEPTH.
./scripts/eval_xgrammar.sh schema configs/eval/xgrammar_qwen3_5_4b.yaml \
    -- --output runs/base_xgrammar/generations.jsonl
```

On the host, run the comparison from the repository root with the same
`datasets/` and `runs/` directories.

```bash
uv run python -m depth.viz.stratified_compare \
    --reference datasets/test.jsonl \
    --label "Base=runs/base/generations.jsonl" \
    --label "DEPTH-4B=runs/depth_4b/generations.jsonl" \
    --out-dir figures/
```

Commands that score or plot raw generations require `--reference` or an
explicit `--allow-partial` for exploratory runs. The evaluation scripts supply the
configured test split. The [analysis guide](analysis/README.md) describes
how to compare systems that use different prompts.

`throughput.json` reports `amortized_sec_per_request`, the elapsed time
divided by the request count. Requests can overlap during batching.
Measuring individual latency requires per-request timestamps.

Both evaluation scripts use `MODEL_PATH` when set, overriding the YAML
`model` field. The XGrammar runs in the paper emitted JSON directly,
skipping the reasoning block. This comparison also changes reasoning
behavior, so it cannot isolate the effect of schema constraints.

XGrammar requires a fresh output directory. With `adapter` set in the YAML,
the wrapper merges it in a temporary directory. To reuse a merged model,
run `./scripts/convert.sh "$ADAPTER" merged/depth-4b` with the base
`MODEL_PATH` exported as above. Then set `MODEL_PATH` to the merged path
and leave `adapter` empty.

## Repository layout

```text
.
├── src/depth/                  importable package (installed via `uv sync`)
│   ├── reward/                 GRPO reward
│   │   ├── kv_f1.py              R_kv — the DEPTH reward (leaf path/value F1)
│   │   ├── ablation.py          R_format / R_path (Appendix A ablation only)
│   │   └── plugin.py            ms-swift glue
│   ├── metrics/                NEST-Bench metrics (PR/TSF/KVF/F1_in/F1_out)
│   │   ├── nest_bench.py         core metric computation
│   │   ├── io_f1.py              in-/out-of-HTML leaf F1
│   │   ├── throughput.py        decode tok/s + req/s
│   │   └── compare_runs.py      cross-run comparison table
│   ├── inference/              XGrammar evaluation with SGLang (Section 5.6)
│   ├── data/                   dataset download + checkpoint upload (Hugging Face Hub)
│   ├── viz/                    stratified comparison figures (Section 5.3)
│   ├── json_tree.py            field paths, leaf values, and set F1
│   ├── responses.py            <think> / JSON parsing and normalisation
│   └── prompt.py               masked prompt loader (Appendix F)
├── analysis/significance/      scoring, statistical tests and figures
├── configs/                    YAML configs + JSON schema
│   ├── sft/                    SFT configs (qwen3_5_2b / 4b)
│   ├── grpo/                   GRPO configs (qwen3_5_2b / 4b)
│   └── eval/                   eval + xgrammar configs + schema.json
├── scripts/                    thin bash wrappers (call `python -m depth.*`)
│   ├── train.sh                SFT / GRPO training entrypoint
│   ├── eval.sh                 NEST-Bench evaluation
│   ├── eval_xgrammar.sh        XGrammar deployment eval (+ throughput)
│   ├── setup_*.sh              env / sft / grpo / eval setup
│   ├── start_grpo_rollout.sh   GRPO rollout server
│   ├── download_model.sh       fetch HF base model
│   └── convert.sh              merge LoRA adapter -> standalone checkpoint
├── prompts/
│   └── pii_masking_prompt.txt    gpt-oss text masking prompts (Appendices C and F)
├── tests/                      host-side unit tests
├── docs/assets/                README media (pipeline animation)
├── Dockerfile[.eval|.grpo]     build instructions for SFT, evaluation and GRPO
├── pyproject.toml, uv.lock     host dependencies (uv, locked)
├── RESULTS.md                  NEST-Bench numbers + reproduction commands
└── README.md
```

## Citation

```bibtex
@inproceedings{depth,
  title     = {DEPTH: Domain-Specialized Post-Training for Deeply Nested HTML-to-JSON Extraction and Imputation},
  author    = {Yamada, Yu and Morota, Yuki},
  booktitle = {EACL 2027 Industry Track},
  year      = {2027}
}
```

## AI assistance

We used an LLM to help generate parts of the code, prepare figures and tables,
and translate the manuscript.

## Contact

Send data questions and takedown requests to [research@studio.design](mailto:research@studio.design).
Report software bugs in [GitHub Issues](https://github.com/studio-design/DEPTH/issues)
using synthetic examples.

## License

- The code, DEPTH LoRA adapters, documentation and evaluation results use
  [CC BY-NC 4.0](LICENSE) for non-commercial use with attribution.
  The Qwen3.5 base-model terms also apply to the LoRA adapters. The base
  weights retain their own license.
- The [NEST-Bench Data Use Agreement](https://huggingface.co/datasets/StudioDesign/NEST-Bench)
  covers the dataset, masked inference prompt and worked example. Use is limited to non-commercial research.
- Third-party models and libraries (Qwen3.5, ms-swift,
  vLLM, SGLang, …) retain their own upstream licenses.
