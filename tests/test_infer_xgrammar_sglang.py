"""Unit tests for depth.inference.xgrammar_sglang.

Pure Python logic only: no SGLang Engine / model / GPU is started.
Heavy dependencies are replaced with `unittest.mock`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import depth.inference.xgrammar_sglang as infer_xgrammar_sglang  # noqa: E402


def test_arg_parser_requires_mode_and_model() -> None:
    """--mode and --model are required."""
    parser = infer_xgrammar_sglang.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_arg_parser_accepts_all_modes() -> None:
    parser = infer_xgrammar_sglang.build_arg_parser()
    for mode in ("schema", "json", "none"):
        args = parser.parse_args(["--mode", mode, "--model", "X"])
        assert args.mode == mode


def test_arg_parser_rejects_unknown_mode() -> None:
    parser = infer_xgrammar_sglang.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "bogus", "--model", "X"])


def test_default_output_includes_mode_and_model() -> None:
    parser = infer_xgrammar_sglang.build_arg_parser()
    args = parser.parse_args(["--mode", "schema", "--model", "/path/to/checkpoint-200"])
    out = infer_xgrammar_sglang._default_output(args)
    assert "schema" in str(out)
    assert "checkpoint-200" in str(out)
    assert out.name == "generations.jsonl"
    out_none = infer_xgrammar_sglang._default_output(
        parser.parse_args(["--mode", "none", "--model", "/path/to/checkpoint-200"])
    )
    assert out != out_none


def test_load_dataset_reads_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "data.jsonl"
    p.write_text(
        '{"input": "a", "output": "[1]"}\n{"input": "b", "output": "[2]"}\n',
        encoding="utf-8",
    )
    items = infer_xgrammar_sglang.load_dataset(p)
    assert items == [
        {"input": "a", "output": "[1]"},
        {"input": "b", "output": "[2]"},
    ]


def test_build_sampling_params_schema_includes_json_schema(tmp_path: Path) -> None:
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        '{"type": "object", "required": ["pages"]}', encoding="utf-8"
    )

    sp = infer_xgrammar_sglang.build_sampling_params(
        mode="schema",
        schema_path=schema_path,
        max_new_tokens=128,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    assert sp["max_new_tokens"] == 128
    assert sp["temperature"] == 0.0
    assert "json_schema" in sp
    assert json.loads(sp["json_schema"])["type"] == "object"


def test_build_sampling_params_schema_requires_existing_file(tmp_path: Path) -> None:
    """A missing schema_path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        infer_xgrammar_sglang.build_sampling_params(
            mode="schema",
            schema_path=tmp_path / "noexist.json",
            max_new_tokens=10,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )


def test_build_sampling_params_json_uses_any_object_schema() -> None:
    sp = infer_xgrammar_sglang.build_sampling_params(
        mode="json",
        schema_path=None,
        max_new_tokens=10,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    assert "json_schema" in sp
    assert json.loads(sp["json_schema"]) == {"type": "object"}


def test_build_sampling_params_none_has_no_constraint() -> None:
    sp = infer_xgrammar_sglang.build_sampling_params(
        mode="none",
        schema_path=None,
        max_new_tokens=10,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    assert "json_schema" not in sp
    assert "regex" not in sp
    assert "ebnf" not in sp


def test_build_sampling_params_top_p_top_k_only_when_sampling() -> None:
    """At temperature=0 (greedy), top_p/top_k are not added."""
    sp_greedy = infer_xgrammar_sglang.build_sampling_params(
        mode="none",
        schema_path=None,
        max_new_tokens=10,
        temperature=0.0,
        top_p=0.9,
        top_k=50,
    )
    assert "top_p" not in sp_greedy
    assert "top_k" not in sp_greedy

    sp_sample = infer_xgrammar_sglang.build_sampling_params(
        mode="none",
        schema_path=None,
        max_new_tokens=10,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
    )
    assert sp_sample["top_p"] == 0.9
    assert sp_sample["top_k"] == 50


def test_render_chat_template_text_uses_apply_chat_template_str_then_truncates() -> (
    None
):
    """With a chat_template, return the str from apply_chat_template(tokenize=False)."""
    tok = MagicMock()
    tok.chat_template = "JINJA"
    tok.apply_chat_template.return_value = "RENDERED_TEXT"
    tok.encode.return_value = [1, 2, 3, 4]  # short -> not truncated

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=10
    )

    assert text == "RENDERED_TEXT"
    tok.apply_chat_template.assert_called_once()
    kwargs = tok.apply_chat_template.call_args.kwargs
    assert kwargs.get("tokenize") is False
    assert kwargs.get("add_generation_prompt") is True
    messages = tok.apply_chat_template.call_args.args[0]
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[1] == {"role": "user", "content": "USR"}
    # encode runs for the length check, but decode is skipped since it's short
    tok.encode.assert_called_once_with("RENDERED_TEXT", add_special_tokens=False)
    tok.decode.assert_not_called()


def test_render_chat_template_text_fallback_when_no_chat_template() -> None:
    """Without a chat_template, fall back to plain concatenation."""
    tok = MagicMock()
    tok.chat_template = None
    tok.encode.return_value = [10, 20, 30]

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=10
    )

    assert "SYS" in text
    assert "USR" in text
    tok.apply_chat_template.assert_not_called()


def test_render_chat_template_text_keeps_short_input() -> None:
    """At or below max_input_tokens, return apply_chat_template's result as-is."""
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.return_value = "ORIGINAL"
    tok.encode.return_value = [1, 2, 3]  # does not exceed max=10

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=10
    )
    assert text == "ORIGINAL"
    tok.decode.assert_not_called()


def test_render_chat_template_text_truncates_left_when_too_long() -> None:
    """When over max_input_tokens, decode the last N tokens back to a string."""
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.return_value = "LONG_TEXT"
    tok.encode.return_value = [10, 20, 30, 40, 50, 60, 70]
    tok.decode.return_value = "TRUNCATED"

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=3
    )
    assert text == "TRUNCATED"
    # decode receives the last 3 tokens
    decoded_ids = tok.decode.call_args.args[0]
    assert decoded_ids == [50, 60, 70]


def test_render_chat_template_text_normalizes_tensor_return_from_encode() -> None:
    """Normalize a tensor returned by encode so len() / slicing work."""
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.return_value = "T"
    fake_tensor = MagicMock()
    fake_tensor.tolist.return_value = [1, 2, 3, 4, 5]  # max=3 -> truncate
    tok.encode.return_value = fake_tensor
    tok.decode.return_value = "TRUNC"

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=3
    )
    assert text == "TRUNC"
    fake_tensor.tolist.assert_called_once()
    assert tok.decode.call_args.args[0] == [3, 4, 5]


def test_render_chat_template_text_unwraps_nested_id_list_from_encode() -> None:
    """A batched encode result (list-of-lists) is flattened to the inner id list."""
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.return_value = "T"
    tok.encode.return_value = [[1, 2, 3, 4, 5]]
    tok.decode.return_value = "TRUNC"

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=3
    )
    assert text == "TRUNC"
    assert tok.decode.call_args.args[0] == [3, 4, 5]


def test_render_chat_template_text_handles_non_str_template_return() -> None:
    """A non-str return from apply_chat_template is coerced via str()."""
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.return_value = None  # abnormal return
    tok.encode.return_value = [1, 2]

    text = infer_xgrammar_sglang.render_chat_template_text(
        tok, "SYS", "USR", max_input_tokens=10
    )
    assert isinstance(text, str)


def test_extract_response_text_handles_dict_with_text() -> None:
    assert infer_xgrammar_sglang._extract_response_text({"text": "hello"}) == "hello"


def test_extract_response_text_handles_alt_keys() -> None:
    assert infer_xgrammar_sglang._extract_response_text({"output_text": "alt"}) == "alt"


def test_extract_response_text_handles_str_directly() -> None:
    assert infer_xgrammar_sglang._extract_response_text("plain") == "plain"


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"other": "value"},
        {"error": "failed", "text": ""},
        {"text": "", "meta_info": {"finish_reason": {"type": "abort"}}},
    ],
)
def test_extract_response_text_reports_engine_failures(result):
    with pytest.raises((ValueError, RuntimeError)):
        infer_xgrammar_sglang._extract_response_text(result)


def test_extract_response_text_keeps_model_parse_failures():
    for text in ("", "truncated JSON{"):
        assert infer_xgrammar_sglang._extract_response_text({"text": text}) == text


def _make_args(
    tmp_path: Path, mode: str = "none", limit: int | None = None
) -> argparse.Namespace:
    """Minimal args namespace for run_inference."""
    prompt = tmp_path / "prompts/system_prompt.masked.txt"
    prompt.parent.mkdir()
    prompt.write_text("SYS\n")
    parser = infer_xgrammar_sglang.build_arg_parser()
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        '{"input": "u1", "output": "[1]"}\n{"input": "u2", "output": "[2]"}\n',
        encoding="utf-8",
    )
    schema_path = tmp_path / "schema.json"
    schema_path.write_text('{"type":"object"}', encoding="utf-8")
    argv = [
        "--mode",
        mode,
        "--model",
        str(tmp_path / "model"),
        "--dataset",
        str(dataset),
        "--output",
        str(tmp_path / "out.jsonl"),
        "--schema-path",
        str(schema_path),
        "--max-new-tokens",
        "16",
    ]
    if limit is not None:
        argv += ["--limit", str(limit)]
    return parser.parse_args(argv)


def _fake_tokenizer_for_prompts() -> MagicMock:
    """Tokenizer mock that returns a prompt string embedding the user_message.

    For the prompt=List[str] path:
    - apply_chat_template returns a str embedding the user_message
    - encode returns a short id list so nothing is truncated (real length ignored)
    """
    tok = MagicMock()
    tok.chat_template = "x"
    tok.apply_chat_template.side_effect = lambda messages, **kw: (
        f"RENDERED:{messages[1]['content']}"
    )
    tok.encode.return_value = [1, 2, 3]  # stays under max_input_tokens
    return tok


def _async_generate_side_effect(prompt_to_response: dict[str, str]):
    """Build an async mock returning a response dict keyed by prompt string."""

    async def _fake(prompt, sampling_params, **kw):
        return {"text": prompt_to_response[prompt]}

    return _fake


def test_run_inference_writes_compute_metrics_compatible_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_inference writes JSONL with response/labels/messages in input order.

    async_generate is per-request; even with out-of-order completion, the JSONL
    order follows the input (dataset) order.
    """
    args = _make_args(tmp_path, mode="none")

    fake_tok = _fake_tokenizer_for_prompts()
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_tokenizer", lambda model_path: fake_tok
    )

    fake_engine = MagicMock()
    fake_engine.async_generate = AsyncMock(
        side_effect=_async_generate_side_effect(
            {"RENDERED:u1": "RESP_u1", "RENDERED:u2": "RESP_u2"}
        )
    )
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_engine", lambda *a, **kw: fake_engine
    )

    rc = infer_xgrammar_sglang.run_inference(args)
    assert rc == 0

    assert fake_tok.apply_chat_template.call_args.args[0][0] == {
        "role": "system",
        "content": "SYS",
    }
    assert fake_engine.async_generate.await_count == 2
    for call in fake_engine.async_generate.await_args_list:
        assert call.kwargs.get("sampling_params") is not None

    lines = [json.loads(line) for line in args.output.read_text().splitlines() if line]
    assert len(lines) == 2
    assert lines[0]["response"] == "RESP_u1"
    assert lines[0]["labels"] == "[1]"
    assert lines[0]["messages"] == [{"role": "user", "content": "u1"}]
    assert lines[1]["response"] == "RESP_u2"
    assert lines[1]["labels"] == "[2]"
    fake_engine.shutdown.assert_called_once()


def test_run_inference_writes_in_input_order_despite_async_completion_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even with out-of-order async completion, JSONL is written in input order."""
    args = _make_args(tmp_path, mode="none")

    fake_tok = _fake_tokenizer_for_prompts()
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_tokenizer", lambda model_path: fake_tok
    )

    # Make u2 finish before u1 (sleep reverses completion order)
    async def _fake(prompt, sampling_params, **kw):
        if prompt == "RENDERED:u1":
            await asyncio.sleep(0.02)
            return {"text": "RESP_u1"}
        else:
            return {"text": "RESP_u2"}

    fake_engine = MagicMock()
    fake_engine.async_generate = AsyncMock(side_effect=_fake)
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_engine", lambda *a, **kw: fake_engine
    )

    rc = infer_xgrammar_sglang.run_inference(args)
    assert rc == 0

    lines = [json.loads(line) for line in args.output.read_text().splitlines() if line]
    # Completion order is u2 -> u1, but JSONL is in input order (u1 -> u2)
    assert lines[0]["response"] == "RESP_u1"
    assert lines[1]["response"] == "RESP_u2"


@pytest.mark.parametrize("failures", [1, 2])
def test_failed_run_is_not_scored_or_resumed(tmp_path, monkeypatch, failures, capsys):
    args = _make_args(tmp_path)
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_tokenizer", lambda _: _fake_tokenizer_for_prompts()
    )
    engine = MagicMock()
    engine.async_generate = AsyncMock(
        side_effect=[RuntimeError("oops")] * failures + ["{}"] * (2 - failures)
    )
    monkeypatch.setattr(infer_xgrammar_sglang, "load_engine", lambda *a, **kw: engine)
    assert infer_xgrammar_sglang.run_inference(args) != 0
    assert f"{failures}/2 requests failed" in capsys.readouterr().err
    assert not args.output.exists()
    engine.shutdown.assert_called_once()

    engine.async_generate = AsyncMock(return_value={"text": "{}"})
    assert infer_xgrammar_sglang.run_inference(args) == 0
    assert engine.async_generate.await_count == 2
    assert len(args.output.read_text().splitlines()) == 2


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_run_inference_rejects_existing_output(tmp_path, monkeypatch, n):
    args = _make_args(tmp_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    before = '{"response":"stale","messages":[]}\n' * n
    args.output.write_text(before)
    sentinel = MagicMock()
    monkeypatch.setattr(infer_xgrammar_sglang, "load_engine", sentinel)
    monkeypatch.setattr(infer_xgrammar_sglang, "load_tokenizer", sentinel)
    assert infer_xgrammar_sglang.run_inference(args) != 0
    sentinel.assert_not_called()
    assert args.output.read_text() == before


def test_concurrent_result_is_never_overwritten(tmp_path, monkeypatch):
    args = _make_args(tmp_path, limit=1)
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_tokenizer", lambda _: _fake_tokenizer_for_prompts()
    )
    engine = MagicMock()

    async def race(**kw):
        args.output.write_text("other run")
        return {"text": "{}"}

    engine.async_generate = race
    monkeypatch.setattr(infer_xgrammar_sglang, "load_engine", lambda *a, **kw: engine)
    assert infer_xgrammar_sglang.run_inference(args) != 0
    assert args.output.read_text() == "other run"
    engine.shutdown.assert_called_once()


def test_run_inference_respects_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--limit truncates the dataset so only the first N items are processed."""
    args = _make_args(tmp_path, mode="none", limit=1)

    fake_tok = _fake_tokenizer_for_prompts()
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_tokenizer", lambda model_path: fake_tok
    )

    fake_engine = MagicMock()
    fake_engine.async_generate = AsyncMock(
        side_effect=_async_generate_side_effect({"RENDERED:u1": "RESP_u1"})
    )
    monkeypatch.setattr(
        infer_xgrammar_sglang, "load_engine", lambda *a, **kw: fake_engine
    )

    rc = infer_xgrammar_sglang.run_inference(args)
    assert rc == 0

    assert fake_engine.async_generate.await_count == 1
    lines = [json.loads(line) for line in args.output.read_text().splitlines() if line]
    assert len(lines) == 1
    assert lines[0]["response"] == "RESP_u1"
    assert lines[0]["labels"] == "[1]"


def test_main_rejects_unmerged_adapter(tmp_path, monkeypatch, capsys):
    args = _make_args(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--mode",
            "none",
            "--model",
            "X",
            "--dataset",
            str(args.dataset),
            "--adapter",
            "unused",
        ],
    )
    with patch.object(infer_xgrammar_sglang, "run_inference") as run:
        assert infer_xgrammar_sglang.main() == 1
    run.assert_not_called()
    assert "--adapter" in capsys.readouterr().err


def test_main_returns_1_when_dataset_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main returns 1 (without running inference) when --dataset does not exist."""
    sentinel = MagicMock()
    monkeypatch.setattr(infer_xgrammar_sglang, "run_inference", sentinel)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--mode",
            "none",
            "--model",
            "X",
            "--dataset",
            str(tmp_path / "noexist.jsonl"),
            "--output",
            str(tmp_path / "out.jsonl"),
        ],
    )
    rc = infer_xgrammar_sglang.main()
    assert rc == 1
    sentinel.assert_not_called()


def test_main_returns_1_when_schema_missing_in_schema_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In --mode schema, a missing --schema-path makes main return 1."""
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"input":"x","output":"y"}\n', encoding="utf-8")

    sentinel = MagicMock()
    monkeypatch.setattr(infer_xgrammar_sglang, "run_inference", sentinel)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--mode",
            "schema",
            "--model",
            "X",
            "--dataset",
            str(dataset),
            "--output",
            str(tmp_path / "out.jsonl"),
            "--schema-path",
            str(tmp_path / "noexist_schema.json"),
        ],
    )
    rc = infer_xgrammar_sglang.main()
    assert rc == 1
    sentinel.assert_not_called()


def test_main_fills_default_output_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When --output is omitted, main populates args.output via _default_output."""
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"input":"x","output":"y"}\n', encoding="utf-8")

    captured_args: list[argparse.Namespace] = []

    def _capture(a: argparse.Namespace) -> int:
        captured_args.append(a)
        return 0

    monkeypatch.setattr(infer_xgrammar_sglang, "run_inference", _capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--mode",
            "none",
            "--model",
            "/some/dir/checkpoint-200",
            "--dataset",
            str(dataset),
        ],
    )
    rc = infer_xgrammar_sglang.main()
    assert rc == 0
    assert len(captured_args) == 1
    out = captured_args[0].output
    assert out == infer_xgrammar_sglang._default_output(captured_args[0])
    assert "none" in str(out)
    assert "checkpoint-200" in str(out)
    assert out.name == "generations.jsonl"


def test_convert_supplies_the_base_for_a_standalone_adapter(tmp_path):
    import os
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts" / "convert.sh"
    swift = tmp_path / "swift"
    swift.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    swift.chmod(0o755)
    cmd = ["bash", str(script), "adapter", "merged"]
    env = {"PATH": os.pathsep.join([str(tmp_path), "/usr/bin", "/bin"])}
    missing = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert missing.returncode != 0 and "MODEL_PATH" in missing.stderr
    env["MODEL_PATH"] = "base snapshot"
    args = subprocess.check_output(cmd, env=env, text=True).splitlines()
    assert args[args.index("--model") + 1] == "base snapshot"
    assert args[args.index("--adapters") + 1] == "adapter"
    assert args[args.index("--output_dir") + 1] == "merged"


def test_wrapper_isolates_merges_and_never_scores_an_incomplete_run(tmp_path):
    """Two adapters with the same basename must not share weights or results."""
    import os
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in ("eval_xgrammar.sh", "setup_env.sh"):
        shutil.copy(root / "scripts" / script, scripts)
    # An unrelated GPU uses 8 GiB. The selected one uses only 1 GiB.
    monitor = tmp_path / "nvidia-smi"
    monitor.write_text(
        '#!/bin/sh\ncase "$*" in *--id=3*) echo 1024 ;; *) echo 8192 ;; esac\n'
    )
    monitor.chmod(0o755)
    # Record wrapper calls and delegate config parsing and timing to real Python.
    for executable in ("swift", "python"):
        stub = tmp_path / executable
        stub.write_text(
            f"#!{sys.executable}\n"
            + """
from pathlib import Path
import json, os, sys
args = sys.argv[1:]
if Path(sys.argv[0]).name == "swift":
    merged = Path(args[args.index("--output_dir")+1])
    merged.mkdir(parents=True)
    (merged / "config.json").write_text(args[args.index("--adapters")+1])
elif args[0] != "-m":
    os.execv(sys.executable, [sys.executable, *args])
elif args[1] == "depth.inference.xgrammar_sglang":
    model = Path(args[args.index("--model")+1])
    if os.environ["TEST_ADAPTER"]:
        assert (model / "config.json").read_text() == os.environ["TEST_ADAPTER"]
    else:
        assert str(model) == os.environ["MODEL_PATH"]
    if os.getenv("FAIL_RUN"):
        sys.exit(7)
    Path(args[args.index("--output")+1]).write_text("complete")
with open("calls", "a") as log:
    print(json.dumps(args), file=log)
"""
        )
        stub.chmod(0o755)

    def run(tag, destination, fail=False, model_path=""):
        adapter = f"{tag}/checkpoint-20" if tag else ""
        (tmp_path / "test.yaml").write_text(f"model: base\nadapter: {adapter}\n")
        return subprocess.run(
            [
                "bash",
                "scripts/eval_xgrammar.sh",
                "schema",
                "test.yaml",
                "--",
                f"--output={destination}/result.jsonl",
                "--dataset=custom.jsonl",
                "--limit",
                "2",
            ],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "PATH": os.pathsep.join([str(tmp_path), "/usr/bin", "/bin"]),
                "MERGED_LOCAL_DIR": str(tmp_path / "merged"),
                "TEST_ADAPTER": adapter,
                "MODEL_PATH": model_path,
                "CUDA_VISIBLE_DEVICES": "3",
                "FAIL_RUN": "1" if fail else "",
            },
            capture_output=True,
            text=True,
        )

    legacy = tmp_path / "merged/checkpoint-20/config.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("old")
    assert run("a", "run1", fail=True).returncode == 7
    log = tmp_path / "calls"
    assert len(log.read_text().splitlines()) == 1  # export only
    for tag, dest, model in (("a", "run1", ""), ("b", "run2", "base snapshot")):
        result = run(tag, dest, model_path=model)
        assert result.returncode == 0, result.stderr
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        assert calls[-4][calls[-4].index("--model") + 1] == (model or "base")
        for call, data, count in (
            (calls[-3], "--dataset", "--limit"),
            (calls[-2], "--reference", "--reference-limit"),
        ):
            assert call[call.index(data) + 1] == "custom.jsonl"
            assert call[call.index(count) + 1] == "2"
        assert calls[-2][1:3] == ["depth.metrics.nest_bench", f"{dest}/result.jsonl"]
        assert calls[-1][1:3] == ["depth.metrics.throughput", f"{dest}/result.jsonl"]
        assert calls[-1][calls[-1].index("--gpu-memory-peak-gb") + 1] == "1.000"
    base = run("", "base", model_path="base snapshot")
    assert base.returncode == 0, base.stderr
    before = log.read_text()
    assert run("b", "run1").returncode != 0
    assert log.read_text() == before
    assert legacy.read_text() == "old"
    assert not list(legacy.parents[1].glob("xgrammar.*"))
