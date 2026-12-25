#!/usr/bin/env python3
"""Inference script for XGrammar constrained / unconstrained decoding (SGLang backend).

The schema runs in Section 5.6 used SGLang with XGrammar and the qwen3
reasoning parser. The recorded outputs started directly with JSON and skipped
the reasoning block. The comparison therefore reflects both changes.

Output JSONL is depth.metrics.nest_bench compatible (`response`, `labels`, `messages`).

Usage:
    # JSON Schema constraint
    python -m depth.inference.xgrammar_sglang \\
        --mode schema \\
        --model /app/merged/.../checkpoint-200 \\
        --schema-path configs/eval/schema.json \\
        --dataset datasets/test.jsonl \\
        --output eval_results_xgrammar/schema/checkpoint-200/generations.jsonl

    # unconstrained baseline
    python -m depth.inference.xgrammar_sglang --mode none --model ... ...

LoRA adapters must be merged into the checkpoint passed to `--model` beforehand
(eval_xgrammar.sh passes a path merged via `swift export --merge_lora true`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tqdm import tqdm

if TYPE_CHECKING:
    import sglang as sgl  # ty: ignore[unresolved-import]  # GPU-only, not installed on host
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from depth.data import section_pairs
from depth.prompt import MASKED_PROMPT_PATH, build_prompt  # noqa: E402

MODES = ("schema", "json", "none")


def load_dataset(path: Path) -> list[dict]:
    """Normalize both the original pairs and the converted training messages."""
    return [{"input": html, "output": gold} for _, html, gold in section_pairs(path)]


def render_chat_template_text(
    tokenizer: "PreTrainedTokenizer | PreTrainedTokenizerFast",
    system_prompt: str,
    user_message: str,
    max_input_tokens: int,
) -> str:
    """Apply the chat template and return the prompt as a string (with left truncation).

    SGLang's scheduler can fail on token IDs with Qwen3.5 and XGrammar, so
    pass the rendered prompt as text. For long prompts, decode the last
    `max_input_tokens` tokens to match `truncation_strategy: left`.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if not isinstance(text, str):
            text = str(text)
    else:
        text = f"{system_prompt}\n\n{user_message}\n"

    ids = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]

    if len(ids) > max_input_tokens:
        ids = ids[-max_input_tokens:]
        text = str(tokenizer.decode(ids, skip_special_tokens=False))

    return text


def build_sampling_params(
    *,
    mode: str,
    schema_path: Path | None,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    """Build the SGLang sampling_params dict according to mode.

    - mode="schema": pass `json_schema` (string)
    - mode="json"  : pass a schema allowing any object
    - mode="none"  : unconstrained (baseline)
    """
    sp: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    if temperature > 0.0:
        sp["top_p"] = top_p
        sp["top_k"] = top_k

    if mode == "none":
        return sp

    if mode == "schema":
        if schema_path is None or not schema_path.exists():
            raise FileNotFoundError(
                f"--mode schema requires --schema-path (not found: {schema_path})"
            )
        schema_str = schema_path.read_text(encoding="utf-8")
        json.loads(schema_str)
        sp["json_schema"] = schema_str
        return sp

    if mode == "json":
        sp["json_schema"] = json.dumps({"type": "object"})
        return sp

    raise ValueError(f"unsupported mode: {mode!r}")


def load_engine(
    model_path: str,
    *,
    dtype: str,
    reasoning_parser: str,
    tp_size: int,
    mem_fraction_static: float,
    context_length: int,
    seed: int,
) -> "sgl.Engine":
    """Initialize the SGLang offline engine with the XGrammar backend."""
    import sglang as sgl  # ty: ignore[unresolved-import]  # GPU-only, not installed on host

    print(
        f"[load] model={model_path} dtype={dtype} tp_size={tp_size} "
        f"mem_fraction_static={mem_fraction_static}",
        file=sys.stderr,
    )
    engine = sgl.Engine(
        model_path=model_path,
        dtype=dtype,
        tp_size=tp_size,
        mem_fraction_static=mem_fraction_static,
        context_length=context_length,
        grammar_backend="xgrammar",
        reasoning_parser=reasoning_parser,
        random_seed=seed,
        trust_remote_code=True,
    )
    print("[load] SGLang Engine startup complete", file=sys.stderr)
    return engine


def load_tokenizer(
    model_path: str,
) -> "PreTrainedTokenizer | PreTrainedTokenizerFast":
    """Load an HF tokenizer for chat_template application and input-length computation.

    The SGLang Engine has its own tokenizer, but prompt-string assembly and left
    truncation are done in Python, so we provide an HF AutoTokenizer separately.
    """
    from transformers import AutoTokenizer

    return cast(
        "PreTrainedTokenizer | PreTrainedTokenizerFast",
        AutoTokenizer.from_pretrained(model_path, trust_remote_code=True),
    )


async def _run_async_inference(
    engine: "sgl.Engine",
    prompts: list[str],
    sampling_params: dict[str, Any],
    labels_list: list[str],
    user_messages: list[str],
    output_path: Path,
    progress: tqdm,
) -> int:
    """Wait for every request. Publish a run in input order only if all completed."""

    async def _one(idx: int) -> tuple[int, str, Exception | None]:
        try:
            out = await engine.async_generate(
                prompt=prompts[idx], sampling_params=sampling_params
            )
            return idx, _extract_response_text(out), None
        except Exception as e:  # report all failed requests before leaving the run
            return idx, "", e

    tasks = [asyncio.create_task(_one(i)) for i in range(len(prompts))]

    results: dict[int, str] = {}
    for coro in asyncio.as_completed(tasks):
        idx, text, err = await coro
        if err is not None:
            print(
                f"[error] sample {idx}: {err.__class__.__name__}: {err}",
                file=sys.stderr,
            )
        else:
            results[idx] = text
        progress.update(1)

    failures = len(prompts) - len(results)
    if failures:
        print(
            f"[error] {failures}/{len(prompts)} requests failed. No results written.",
            file=sys.stderr,
        )
        return failures

    # A concurrent invocation may have finished since the initial path check.
    with output_path.open("x", encoding="utf-8") as f:
        for i in range(len(prompts)):
            row = {
                "response": results[i],
                "labels": labels_list[i],
                "messages": [{"role": "user", "content": user_messages[i]}],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


def _extract_response_text(out: dict[str, Any] | str | None) -> str:
    """Preserve the returned text for the shared response parser and scorer."""
    if isinstance(out, dict):
        meta = out.get("meta_info")
        reason = meta.get("finish_reason") if isinstance(meta, dict) else None
        if isinstance(reason, dict):
            reason = reason.get("type")
        if out.get("error") or reason in ("abort", "error"):
            raise RuntimeError("SGLang reported a failed request")
        text = out.get("text")
        if isinstance(text, str):
            return text
        # Fallback for key-name differences across SGLang versions
        for key in ("output_text", "completion", "generated_text"):
            v = out.get(key)
            if isinstance(v, str):
                return v
    if isinstance(out, str):
        return out
    raise ValueError("SGLang returned no text field")


def run_inference(args: argparse.Namespace) -> int:
    """Generate a fresh evaluation file. A line count cannot identify a run."""
    if args.output.exists():
        print(
            f"[error] Existing output: {args.output}. Choose a fresh --output.",
            file=sys.stderr,
        )
        return 1
    # Match the prompt file passed to Swift via --system, without trailing LFs.
    prompt_file = args.dataset.parent / MASKED_PROMPT_PATH
    system_prompt = build_prompt(prompt_file=prompt_file).rstrip("\n")
    print(
        f"[prompt] system_prompt built ({len(system_prompt):,} chars)",
        file=sys.stderr,
    )

    dataset = load_dataset(args.dataset)
    if args.limit is not None:
        if args.limit < 1:
            print("[error] --limit must be positive", file=sys.stderr)
            return 1
        dataset = dataset[: args.limit]
    total = len(dataset)
    if not total:
        print("[error] Empty evaluation dataset", file=sys.stderr)
        return 1
    print(f"[dataset] {total} items (limit={args.limit})", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.model)
    # SGLang rejects requests that fill the context exactly. Leave room
    # for the scheduler within Qwen3.5's context limit.
    CONTEXT_BUFFER = 1024
    MODEL_MAX_CONTEXT = 262144
    sampling_params = build_sampling_params(
        mode=args.mode,
        schema_path=args.schema_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    print(
        "[sampling] "
        + ", ".join(
            f"{k}={('<schema>' if k == 'json_schema' else v)}"
            for k, v in sampling_params.items()
        ),
        file=sys.stderr,
    )

    prompts: list[str] = []
    labels_list: list[str] = []
    user_messages: list[str] = []
    for item in dataset:
        user_msg = item["input"]
        labels = item["output"]
        text = render_chat_template_text(
            tokenizer, system_prompt, user_msg, args.max_input_tokens
        )
        prompts.append(text)
        labels_list.append(labels)
        user_messages.append(user_msg)

    engine = load_engine(
        args.model,
        dtype=args.torch_dtype,
        reasoning_parser=args.reasoning_parser,
        tp_size=args.tp_size,
        mem_fraction_static=args.mem_fraction_static,
        context_length=min(
            MODEL_MAX_CONTEXT,
            args.max_input_tokens + args.max_new_tokens + CONTEXT_BUFFER,
        ),
        seed=args.seed,
    )

    start = time.time()
    progress = tqdm(total=total, desc="infer", file=sys.stderr)
    try:
        failures = asyncio.run(
            _run_async_inference(
                engine=engine,
                prompts=prompts,
                sampling_params=sampling_params,
                labels_list=labels_list,
                user_messages=user_messages,
                output_path=args.output,
                progress=progress,
            )
        )
    except FileExistsError:
        print(f"[error] Output already claimed: {args.output}", file=sys.stderr)
        return 1
    finally:
        progress.close()
        try:
            engine.shutdown()
        except Exception:  # noqa: BLE001 - shutdown failure is not fatal
            pass

    elapsed = time.time() - start
    if failures:
        return 1
    print(
        f"[done] {total}/{total} items, elapsed {elapsed:.1f}s "
        f"({elapsed / total:.1f}s/sample)",
        file=sys.stderr,
    )
    print(f"[done] output: {args.output}", file=sys.stderr)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="XGrammar constrained / unconstrained inference (SGLang backend)",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        required=True,
        help="constraint mode: schema=JSON Schema, json=any JSON object, none=unconstrained",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model name or local merged checkpoint path",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/test.jsonl"),
        help="input JSONL dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSONL (default: eval_results_xgrammar/{mode}/{model_basename}/generations.jsonl)",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=Path("configs/eval/schema.json"),
        help="JSON Schema referenced when --mode schema",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=81920,
        help="maximum generated tokens per sample (default: %(default)s)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="generation temperature (0.0 for greedy)",
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="top-p sampling threshold"
    )
    parser.add_argument("--top-k", type=int, default=1, help="top-k sampling cutoff")
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=32768,
        help="keep the last N input tokens (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="max number of samples to process (for sanity checks)",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "auto"],
        help="dtype for the SGLang Engine",
    )
    parser.add_argument(
        "--reasoning-parser",
        type=str,
        default="qwen3",
        help="SGLang reasoning parser used for the reported runs (default: qwen3)",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="SGLang tensor parallel size",
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.9,
        help="GPU memory fraction for the SGLang KV cache (0.0-1.0). Keep in sync with sglang_mem_fraction_static in configs/eval/qwen3_5_4b.yaml",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="unsupported here. Pass a pre-merged checkpoint to --model.",
    )
    return parser


def _default_output(args: argparse.Namespace) -> Path:
    """Build the default output path when --output is not given."""
    model_basename = args.model.rstrip("/").split("/")[-1]
    return Path(f"eval_results_xgrammar/{args.mode}/{model_basename}/generations.jsonl")


def main() -> int:
    args = build_arg_parser().parse_args()

    if args.output is None:
        args.output = _default_output(args)

    if not args.dataset.exists():
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return 1
    if args.mode == "schema" and not args.schema_path.exists():
        print(
            f"error: schema file not found: {args.schema_path}",
            file=sys.stderr,
        )
        return 1

    if args.adapter is not None:
        print(
            "[error] --adapter is unsupported. Pass a merged checkpoint to --model.",
            file=sys.stderr,
        )
        return 1

    print("=" * 60, file=sys.stderr)
    print("XGrammar inference (SGLang backend)", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    print(f"mode             : {args.mode}", file=sys.stderr)
    print(f"model            : {args.model}", file=sys.stderr)
    print(f"dataset          : {args.dataset}", file=sys.stderr)
    print(f"output           : {args.output}", file=sys.stderr)
    if args.mode == "schema":
        print(f"schema           : {args.schema_path}", file=sys.stderr)
    print(f"max_new_tokens   : {args.max_new_tokens}", file=sys.stderr)
    print(f"max_input_tokens : {args.max_input_tokens}", file=sys.stderr)
    print(f"temperature      : {args.temperature}", file=sys.stderr)
    print(f"dtype            : {args.torch_dtype}", file=sys.stderr)
    print(
        "batch            : continuous (all prompts submitted at once)", file=sys.stderr
    )
    print(f"reasoning_parser : {args.reasoning_parser}", file=sys.stderr)
    print(f"tp_size          : {args.tp_size}", file=sys.stderr)
    print(f"mem_fraction     : {args.mem_fraction_static}", file=sys.stderr)
    if args.limit:
        print(f"limit            : {args.limit}", file=sys.stderr)
    print("=" * 60, file=sys.stderr)

    return run_inference(args)


if __name__ == "__main__":
    sys.exit(main())
