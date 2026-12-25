"""Unit tests for depth.metrics.throughput.

Use a fake tokenizer instead of loading a real one to keep CI lightweight.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import depth.metrics.throughput as throughput_mod  # noqa: E402
from depth.metrics.throughput import (  # noqa: E402
    build_arg_parser,
    compute_throughput,
    count_tokens,
    load_responses,
    load_tokenizer,
    log_to_wandb,
    main,
    print_report,
)


class FakeTokenizer:
    """Simple tokenizer returning len(text) // 3 as the token count.

    No need to mimic real BPE behavior; only checks that the aggregation
    logic works as expected.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        n = max(len(text) // 3, 1) if text else 0
        return list(range(n))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_load_responses_basic(tmp_path: Path) -> None:
    path = tmp_path / "gen.jsonl"
    _write_jsonl(
        path,
        [
            {"response": "abc"},
            {"response": "defghi"},
            {"response": "x"},
        ],
    )

    out = load_responses(path)

    assert out == ["abc", "defghi", "x"]


@pytest.mark.parametrize("bad", ["not JSON", "{}", '{"response":null}'])
def test_load_responses_rejects_incomplete_runs(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "gen.jsonl"
    path.write_text('{"response":"ok"}\n' + bad + "\n")
    with pytest.raises(ValueError):
        load_responses(path)


def test_load_responses_counts_empty_completions(tmp_path: Path) -> None:
    path = tmp_path / "gen.jsonl"
    path.write_text('{"response":""}\n\n{"response":"ok"}\n')
    assert load_responses(path) == ["", "ok"]


def test_load_responses_strip_think(tmp_path: Path) -> None:
    path = tmp_path / "gen.jsonl"
    _write_jsonl(
        path,
        [
            {"response": "<think>plan</think>final-answer"},
            {"response": "no-think-tag"},
        ],
    )

    out = load_responses(path, strip_think=True)

    assert out == ["final-answer", "no-think-tag"]


def test_load_responses_non_string_value(tmp_path: Path) -> None:
    """Non-string response values (e.g. dict) are JSON-serialized to a string."""
    path = tmp_path / "gen.jsonl"
    _write_jsonl(path, [{"response": {"k": 1}}])

    out = load_responses(path)

    assert out == ['{"k": 1}']


def test_load_responses_custom_key(tmp_path: Path) -> None:
    path = tmp_path / "gen.jsonl"
    _write_jsonl(path, [{"prediction": "alt-key"}])

    out = load_responses(path, response_key="prediction")

    assert out == ["alt-key"]


def test_count_tokens_with_fake_tokenizer() -> None:
    tok = FakeTokenizer()
    responses = ["abc", "abcdef", "abcdefghi"]  # 1, 2, 3 tokens

    total, per_sample = count_tokens(responses, tok)

    assert per_sample == [1, 2, 3]
    assert total == 6


def test_count_tokens_empty_list() -> None:
    tok = FakeTokenizer()

    total, per_sample = count_tokens([], tok)

    assert total == 0
    assert per_sample == []


def test_compute_throughput_writes_json_and_returns_dict(tmp_path: Path) -> None:
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(
        gen,
        [
            {"response": "abc"},  # 1 token
            {"response": "abcdef"},  # 2 tokens
        ],
    )

    result = compute_throughput(
        gen,
        elapsed_sec=2.0,
        tokenizer=FakeTokenizer(),
        model_label="fake/Qwen-fp8",
    )

    assert result["samples"] == 2
    assert result["total_output_tokens"] == 3
    assert result["elapsed_sec"] == 2.0
    assert result["tokens_per_sec"] == pytest.approx(1.5)
    assert result["mean_output_tokens"] == pytest.approx(1.5)
    assert result["model"] == "fake/Qwen-fp8"
    assert result["strip_think"] is False

    saved = json.loads((tmp_path / "throughput.json").read_text(encoding="utf-8"))
    assert saved["total_output_tokens"] == 3
    assert saved["tokens_per_sec"] == pytest.approx(1.5)


def test_compute_throughput_custom_output(tmp_path: Path) -> None:
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abc"}])
    out = tmp_path / "subdir" / "tp.json"

    compute_throughput(
        gen,
        elapsed_sec=1.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
        output=out,
    )

    assert out.exists()


def test_compute_throughput_rejects_non_positive_elapsed(tmp_path: Path) -> None:
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abc"}])

    with pytest.raises(ValueError, match="elapsed_sec must be positive"):
        compute_throughput(
            gen,
            elapsed_sec=0.0,
            tokenizer=FakeTokenizer(),
            model_label="m",
        )


def test_compute_throughput_rejects_empty_file(tmp_path: Path) -> None:
    gen = tmp_path / "generations.jsonl"
    gen.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no responses found"):
        compute_throughput(
            gen,
            elapsed_sec=1.0,
            tokenizer=FakeTokenizer(),
            model_label="m",
        )


def test_compute_throughput_includes_amortized_sec_per_request(tmp_path: Path) -> None:
    """Report wall time divided by request count under batching."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(
        gen,
        [
            {"response": "abc"},
            {"response": "def"},
            {"response": "ghi"},
            {"response": "jkl"},
        ],
    )

    result = compute_throughput(
        gen,
        elapsed_sec=10.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
    )

    # 4 samples in 10 sec -> 2.5 sec/sample
    assert result["amortized_sec_per_request"] == pytest.approx(2.5)
    assert "mean_latency_sec" not in result


def test_compute_throughput_includes_req_per_sec(tmp_path: Path) -> None:
    """Result includes requests per second (= samples / elapsed = 1 / amortized_sec_per_request)."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(
        gen,
        [
            {"response": "abc"},
            {"response": "def"},
            {"response": "ghi"},
            {"response": "jkl"},
        ],
    )

    result = compute_throughput(
        gen,
        elapsed_sec=10.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
    )

    # 4 samples in 10 sec -> 0.4 req/s (= 1 / amortized_sec_per_request)
    assert result["req_per_sec"] == pytest.approx(0.4)
    assert result["req_per_sec"] == pytest.approx(
        1.0 / result["amortized_sec_per_request"]
    )


def test_compute_throughput_accepts_gpu_memory_peak(tmp_path: Path) -> None:
    """Passing gpu_memory_peak_gb is reflected in both the result and JSON."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abc"}])

    result = compute_throughput(
        gen,
        elapsed_sec=1.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
        gpu_memory_peak_gb=12.34,
    )

    assert result["gpu_memory_peak_gb"] == pytest.approx(12.34)
    saved = json.loads((tmp_path / "throughput.json").read_text(encoding="utf-8"))
    assert saved["gpu_memory_peak_gb"] == pytest.approx(12.34)


def test_compute_throughput_omits_gpu_memory_when_none(tmp_path: Path) -> None:
    """gpu_memory_peak_gb=None omits the field from the result (backward compat)."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abc"}])

    result = compute_throughput(
        gen,
        elapsed_sec=1.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
    )

    assert "gpu_memory_peak_gb" not in result


def test_compute_throughput_strip_think_changes_token_count(tmp_path: Path) -> None:
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(
        gen,
        [
            {"response": "<think>longlonglonglonglong</think>abc"},
        ],
    )

    with_think = compute_throughput(
        gen,
        elapsed_sec=1.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
        output=tmp_path / "with.json",
        strip_think=False,
    )
    without_think = compute_throughput(
        gen,
        elapsed_sec=1.0,
        tokenizer=FakeTokenizer(),
        model_label="m",
        output=tmp_path / "without.json",
        strip_think=True,
    )

    assert without_think["total_output_tokens"] < with_think["total_output_tokens"]
    assert without_think["strip_think"] is True
    assert with_think["strip_think"] is False


class TestBuildArgParser:
    """Argument contract of the CLI (Sec 5.5 throughput entry point)."""

    def test_requires_positional_model_and_elapsed_sec(self) -> None:
        """generations_file, --model and --elapsed-sec are all required."""
        parser = build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])
        with pytest.raises(SystemExit):
            parser.parse_args(["gen.jsonl"])
        with pytest.raises(SystemExit):
            parser.parse_args(["gen.jsonl", "--model", "m"])

    def test_optional_defaults(self) -> None:
        """Optional flags default to the documented values."""
        args = build_arg_parser().parse_args(
            ["gen.jsonl", "--model", "m", "--elapsed-sec", "1.0"]
        )
        assert args.generations_file == Path("gen.jsonl")
        assert args.model == "m"
        assert args.elapsed_sec == 1.0
        assert args.response_key == "response"
        assert args.strip_think is False
        assert args.tokenizer_fallback is None
        assert args.gpu_memory_peak_gb is None
        assert args.output is None
        assert args.wandb_run is None


def test_main_happy_path_returns_0_and_writes_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full CLI path: rc 0, throughput.json written, report printed to stdout."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abcdef"}, {"response": "abcdefghi"}])

    monkeypatch.setattr(
        throughput_mod, "load_tokenizer", lambda *a, **kw: FakeTokenizer()
    )
    monkeypatch.setattr(
        sys, "argv", ["prog", str(gen), "--model", "fake/m", "--elapsed-sec", "2.0"]
    )

    rc = main()

    assert rc == 0
    assert (tmp_path / "throughput.json").exists()
    captured = capsys.readouterr()
    assert "Throughput Report" in captured.out
    assert "Amortized time/req" in captured.out
    assert "latency" not in captured.out.lower()


def test_main_returns_1_when_generations_file_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing input file short-circuits to rc 1 before any tokenizer load."""
    missing = tmp_path / "nope.jsonl"
    # load_tokenizer fails the test if called: proves the early return runs first.
    monkeypatch.setattr(
        throughput_mod,
        "load_tokenizer",
        lambda *a, **kw: pytest.fail("load_tokenizer must not run for a missing file"),
    )
    monkeypatch.setattr(
        sys, "argv", ["prog", str(missing), "--model", "m", "--elapsed-sec", "1.0"]
    )

    rc = main()

    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_main_returns_1_on_bad_elapsed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-positive --elapsed-sec surfaces compute_throughput's ValueError as rc 1."""
    gen = tmp_path / "generations.jsonl"
    _write_jsonl(gen, [{"response": "abc"}])

    monkeypatch.setattr(
        throughput_mod, "load_tokenizer", lambda *a, **kw: FakeTokenizer()
    )
    monkeypatch.setattr(
        sys, "argv", ["prog", str(gen), "--model", "m", "--elapsed-sec", "0"]
    )

    rc = main()

    assert rc == 1
    assert "elapsed_sec must be positive" in capsys.readouterr().err


def test_log_to_wandb_emits_throughput_prefixed_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All logged keys live under the throughput/* namespace (no global clashes)."""
    fake_wandb = MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    result = {
        "tokens_per_sec": 1.5,
        "req_per_sec": 0.4,
        "total_output_tokens": 3,
        "elapsed_sec": 2.0,
        "samples": 2,
        "mean_output_tokens": 1.5,
        "amortized_sec_per_request": 5.0,
    }
    log_to_wandb(result, wandb_run="r", wandb_project="p")

    fake_wandb.init.assert_called_once()
    payload = fake_wandb.log.call_args.args[0]
    assert payload
    assert all(k.startswith("throughput/") for k in payload)
    assert "throughput/gpu_memory_peak_gb" not in payload
    fake_wandb.finish.assert_called_once()


def test_print_report_shows_gpu_line_only_when_present(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The GPU memory footer line appears iff gpu_memory_peak_gb is in the result."""
    base = {
        "model": "m",
        "samples": 2,
        "total_output_tokens": 3,
        "elapsed_sec": 2.0,
        "tokens_per_sec": 1.5,
        "req_per_sec": 0.4,
        "mean_output_tokens": 1.5,
        "amortized_sec_per_request": 5.0,
    }

    print_report(base)
    assert "GPU memory peak" not in capsys.readouterr().out

    print_report({**base, "gpu_memory_peak_gb": 12.34})
    assert "GPU memory peak" in capsys.readouterr().out


def test_load_tokenizer_uses_fallback_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary load failure retries with the fallback model (no real model loaded)."""
    sentinel = FakeTokenizer()

    def fake_from_pretrained(name: str, **kw: object) -> object:
        if name == "primary/broken":
            raise RuntimeError("boom")
        assert name == "fallback/ok"
        return sentinel

    fake_auto = MagicMock()
    fake_auto.from_pretrained.side_effect = fake_from_pretrained
    monkeypatch.setattr("transformers.AutoTokenizer", fake_auto, raising=False)

    out = load_tokenizer("primary/broken", fallback="fallback/ok")

    assert out is sentinel
    assert fake_auto.from_pretrained.call_count == 2


def test_count_tokens_uses_add_special_tokens_false() -> None:
    """Pure generated tokens only: encode is called with add_special_tokens=False."""
    spy = MagicMock()
    spy.encode.return_value = [0, 1]

    count_tokens(["abc"], spy)

    spy.encode.assert_called_once_with("abc", add_special_tokens=False)
