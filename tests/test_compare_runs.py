"""Unit tests for depth.metrics.compare_runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from depth.metrics.compare_runs import (  # noqa: E402
    build_arg_parser,
    build_rows,
    format_markdown,
    load_run,
    main,
    parse_label,
    write_csv,
)


def _write_run(
    dir_: Path,
    *,
    metrics: dict | None = None,
    throughput: dict | None = None,
) -> Path:
    """Create a fake eval result directory."""
    dir_.mkdir(parents=True, exist_ok=True)
    if metrics is not None:
        (dir_ / "generations.metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )
    if throughput is not None:
        (dir_ / "throughput.json").write_text(json.dumps(throughput), encoding="utf-8")
    return dir_


def test_parse_label_basic() -> None:
    name, path = parse_label("2B BF16=eval_results_bf16_2b")
    assert name == "2B BF16"
    assert path == Path("eval_results_bf16_2b")


def test_parse_label_rejects_missing_equals() -> None:
    with pytest.raises(Exception, match="NAME=PATH"):
        parse_label("no-equals")


def test_parse_label_rejects_empty_components() -> None:
    with pytest.raises(Exception, match="empty"):
        parse_label("=path-only")


def test_load_run_both_files_present(tmp_path: Path) -> None:
    d = _write_run(
        tmp_path / "run1",
        metrics={"PR": 0.95, "TSF": 0.62, "KVF": 0.48},
        throughput={
            "tokens_per_sec": 1200.5,
            "req_per_sec": 0.69,
            "gpu_memory_peak_gb": 5.2,
        },
    )

    result = load_run("X", d)

    assert result.metrics["PR"] == 0.95
    assert result.throughput["tokens_per_sec"] == 1200.5


def test_load_run_missing_files_returns_empty_dicts(tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    result = load_run("X", d)
    assert result.metrics == {}
    assert result.throughput == {}


def test_build_rows_with_baseline_includes_ratios(tmp_path: Path) -> None:
    d1 = _write_run(
        tmp_path / "r1",
        metrics={
            "PR": 0.95,
            "TSF": 0.62,
            "KVF": 0.48,
            "F1_in": 0.5,
            "F1_out": 0.4,
        },
        throughput={
            "tokens_per_sec": 1000.0,
            "req_per_sec": 1.0,
            "gpu_memory_peak_gb": 5.0,
        },
    )
    d2 = _write_run(
        tmp_path / "r2",
        metrics={
            "PR": 0.93,
            "TSF": 0.65,
            "KVF": 0.53,
            "F1_in": 0.55,
            "F1_out": 0.42,
        },
        throughput={
            "tokens_per_sec": 1500.0,
            "req_per_sec": 1.25,
            "gpu_memory_peak_gb": 4.0,
        },
    )

    runs = [load_run("2B BF16", d1), load_run("4B FP8", d2)]
    header, rows = build_rows(
        runs,
        metric_keys=("PR", "TSF", "KVF"),
        baseline_label="2B BF16",
    )

    assert header[0] == "Model"
    assert "tok/s↑" in header
    assert "req/s↑" in header
    assert "GPU Mem(GB)↓" in header

    assert "(1.00x)" in rows[0][-3]  # tok/s
    assert "(1.50x)" in rows[1][-3]
    assert "(1.25x)" in rows[1][-2]


def test_build_rows_handles_missing_throughput(tmp_path: Path) -> None:
    d = _write_run(tmp_path / "r", metrics={"PR": 0.9}, throughput=None)
    runs = [load_run("X", d)]
    _, rows = build_rows(runs, metric_keys=("PR",), baseline_label="X")
    # tok/s / req/s / memory are N/A
    assert rows[0][-1] == "N/A"
    assert rows[0][-2].startswith("N/A")
    assert rows[0][-3].startswith("N/A")


def test_format_markdown_returns_pipe_table() -> None:
    header = ["Model", "PR↑", "tok/s↑"]
    rows = [["A", "0.95", "1000"], ["B", "0.93", "1500"]]
    md = format_markdown(header, rows)

    assert md.startswith("| Model")
    assert "| PR↑" in md
    assert "0.95" in md
    assert "1500" in md
    # header + separator + 2 rows = 4 lines
    assert md.strip().count("\n") == 3


def test_write_csv_produces_readable_csv(tmp_path: Path) -> None:
    header = ["Model", "PR"]
    rows = [["A", "0.95"], ["B", "0.93"]]
    out = tmp_path / "out.csv"

    write_csv(out, header, rows)

    content = out.read_text(encoding="utf-8")
    assert "Model,PR" in content
    assert "A,0.95" in content
    assert "B,0.93" in content


def test_build_rows_without_baseline_has_no_ratio(tmp_path: Path) -> None:
    d = _write_run(
        tmp_path / "r",
        metrics={"PR": 0.9},
        throughput={"tokens_per_sec": 1000.0, "req_per_sec": 1.0},
    )
    runs = [load_run("X", d)]
    _, rows = build_rows(runs, metric_keys=("PR",), baseline_label=None)

    assert rows[0][-3] == "1000.00"
    assert rows[0][-2] == "1.0000"
    assert "x)" not in rows[0][-3]
    assert "x)" not in rows[0][-2]


def test_build_rows_non_numeric_metric_is_na(tmp_path: Path) -> None:
    d = _write_run(tmp_path / "r", metrics={"PR": "not-a-number"})
    runs = [load_run("X", d)]
    _, rows = build_rows(runs, metric_keys=("PR",), baseline_label=None)

    assert rows[0][1] == "N/A"


def test_format_markdown_empty_rows_raises_type_error() -> None:
    # With no rows, max() receives only the integer header width.
    with pytest.raises(TypeError):
        format_markdown(["Model", "PR"], [])


class TestBuildArgParser:
    def test_label_parsed_into_name_path_pairs(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--label", "A=foo", "--label", "B=bar"])
        assert args.label == [("A", Path("foo")), ("B", Path("bar"))]

    def test_metric_keys_default(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--label", "A=foo"])
        assert args.metric_keys == ["PR", "TSF", "KVF", "F1_in", "F1_out"]

    def test_optional_flags_default_to_none(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--label", "A=foo"])
        assert args.baseline is None
        assert args.output is None
        assert args.csv is None

    def test_label_is_required(self) -> None:
        parser = build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])


class TestMain:
    def test_main_renders_table_to_stdout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ) -> None:
        d1 = _write_run(
            tmp_path / "r1",
            metrics={"PR": 0.95, "TSF": 0.62, "KVF": 0.48},
            throughput={
                "tokens_per_sec": 1000.0,
                "req_per_sec": 1.0,
                "gpu_memory_peak_gb": 5.0,
            },
        )
        d2 = _write_run(
            tmp_path / "r2",
            metrics={"PR": 0.93, "TSF": 0.65, "KVF": 0.53},
            throughput={
                "tokens_per_sec": 1500.0,
                "req_per_sec": 1.25,
                "gpu_memory_peak_gb": 4.0,
            },
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare_runs",
                "--label",
                f"2B BF16={d1}",
                "--label",
                f"4B FP8={d2}",
            ],
        )

        rc = main()

        assert rc == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0].startswith("| Model")

    def test_main_writes_output_and_csv_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d1 = _write_run(
            tmp_path / "r1",
            metrics={"PR": 0.95},
            throughput={"tokens_per_sec": 1000.0, "req_per_sec": 1.0},
        )
        md_out = tmp_path / "sub" / "comparison.md"
        csv_out = tmp_path / "sub" / "comparison.csv"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare_runs",
                "--label",
                f"X={d1}",
                "--output",
                str(md_out),
                "--csv",
                str(csv_out),
            ],
        )

        rc = main()

        assert rc == 0
        assert md_out.read_text(encoding="utf-8").startswith("| Model")
        assert "Model" in csv_out.read_text(encoding="utf-8")
