"""Unit tests for depth.viz.stratified_compare."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use(
    "Agg"
)  # headless backend; must precede the pyplot import in the viz module

from depth.viz.stratified_compare import (  # noqa: E402
    PAPER_FIGURE_KEYS,
    FALLBACK_COLORS,
    _group_mean,
    _sample_metrics,
    assign_colors,
    collect_samples,
    main,
    parse_label,
)

# SiteDOM-shaped gold: one page, one titled leaf at depth 1.
_GOLD = {"pages": [{"view": {"children": [{"title": "Hello"}]}}]}
_GOLD_STR = json.dumps(_GOLD)


def _record(labels: str, response: str, html: str = "x") -> dict:
    """A generations.jsonl record: gold labels, raw response, input HTML."""
    return {"labels": labels, "response": response, "messages": [{"content": html}]}


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    """Serialize records to a generations.jsonl at path."""
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


class TestGroupMean:
    def test_groups_by_axis_and_averages(self):
        rows = [
            {"depth": 1, "KVF": 0.0},
            {"depth": 1, "KVF": 1.0},
            {"depth": 2, "KVF": 1.0},
        ]
        keys, means = _group_mean(rows, "depth", "KVF")
        assert keys == [1, 2]
        assert means == [0.5, 1.0]

    def test_keys_are_returned_sorted(self):
        rows = [{"depth": d, "KVF": 1.0} for d in (5, 1, 3)]
        keys, _ = _group_mean(rows, "depth", "KVF")
        assert keys == [1, 3, 5]

    def test_none_values_are_skipped(self):
        # None metrics are excluded from the bucket, not counted as zero.
        rows = [
            {"depth": 1, "KVF": 1.0},
            {"depth": 1, "KVF": None},
        ]
        keys, means = _group_mean(rows, "depth", "KVF")
        assert keys == [1]
        assert means == [1.0]


class TestSampleMetrics:
    @pytest.mark.parametrize("native_response", [True, False])
    @pytest.mark.parametrize("native_labels", [True, False])
    def test_json_objects_and_text_match_standard_scores(
        self, native_response, native_labels
    ):
        from significance.scores import score_record

        row = _record(_GOLD_STR, _GOLD_STR, html="<p>Hello</p>")
        if native_response:
            row["response"] = _GOLD
        if native_labels:
            row["labels"] = _GOLD
        sample = _sample_metrics(row)
        assert sample is not None
        score = score_record(row, None)
        for metric in ("TSF", "KVF", "F1_in", "F1_out"):
            assert sample[metric] == score[metric.lower()] == 1
        assert sample["PR"] == score["parse_ok"] == 1

    @pytest.mark.parametrize("gold", ["not json", "[1, 2, 3]", "123"])
    def test_unusable_gold_is_rejected(self, gold):
        with pytest.raises(ValueError):
            _sample_metrics(_record(gold, _GOLD_STR))

    def test_parse_failure_zeroes_tsf_kvf(self):
        # A parse failure produces empty prediction sets for both partitions.
        m = _sample_metrics(_record(_GOLD_STR, "totally not json", html="<p>hello</p>"))
        assert m is not None
        assert m["PR"] == 0.0
        assert m["TSF"] == 0.0
        assert m["KVF"] == 0.0
        assert m["F1_in"] == 0.0
        assert m["F1_out"] == 1.0  # gold_out split empty -> both-empty F1 -> 1

    def test_perfect_prediction_scores_one(self):
        m = _sample_metrics(_record(_GOLD_STR, _GOLD_STR, html="<p>hello</p>"))
        assert m is not None
        assert m["depth"] == 1
        assert m["width"] == 1
        assert m["PR"] == 1.0
        assert m["TSF"] == 1.0
        assert m["KVF"] == 1.0
        assert m["F1_in"] == 1.0
        assert m["F1_out"] == 1.0


class TestMain:
    def test_default_metrics_write_paper_figures(self, tmp_path: Path):
        gens = _write_jsonl(
            tmp_path / "gen.jsonl",
            [_record(_GOLD_STR, _GOLD_STR, html="hello")],
        )
        out_dir = tmp_path / "figs"

        rc = main(
            [
                "--reference",
                str(gens),
                "--label",
                f"M={gens}",
                "--out-dir",
                str(out_dir),
            ]
        )

        assert rc == 0
        written = {p.name for p in out_dir.iterdir()}
        assert written == {f"compare_{k}.png" for k in PAPER_FIGURE_KEYS}
        assert "compare_PR.png" not in written

    def test_no_valid_model_returns_one(self, tmp_path: Path):
        # Empty file passes parse_label but yields zero rows -> no model survives.
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        out_dir = tmp_path / "figs"

        rc = main(
            ["--allow-partial", "--label", f"M={empty}", "--out-dir", str(out_dir)]
        )

        assert rc == 1
        assert not any(out_dir.iterdir())


class TestParseLabel:
    # viz.parse_label validates path existence (compare_runs.parse_label only splits NAME=PATH).
    def test_rejects_missing_equals(self):
        with pytest.raises(Exception, match="NAME=PATH"):
            parse_label("no-equals")

    def test_rejects_empty_name(self):
        with pytest.raises(Exception, match="empty NAME"):
            parse_label("=only-path")

    def test_rejects_nonexistent_path(self):
        with pytest.raises(Exception, match="does not exist"):
            parse_label("M=/no/such/file.jsonl")

    def test_pools_multiple_comma_separated_paths(self, tmp_path: Path):
        p1 = tmp_path / "a.jsonl"
        p2 = tmp_path / "b.jsonl"
        p1.write_text("", encoding="utf-8")
        p2.write_text("", encoding="utf-8")

        name, paths = parse_label(f"M={p1},{p2}")
        assert name == "M"
        assert paths == [p1, p2]


class TestAssignColors:
    def test_known_names_use_default_palette(self):
        colors = assign_colors(["base", "DEPTH"])
        assert colors["base"] == "#7f7f7f"
        assert colors["DEPTH"] == "#2ca02c"

    def test_unknown_names_cycle_fallback_colors(self):
        colors = assign_colors(["x", "y"])
        assert colors["x"] == FALLBACK_COLORS[0]
        assert colors["y"] == FALLBACK_COLORS[1]

    def test_unknown_names_wrap_modulo_fallback_length(self):
        n = len(FALLBACK_COLORS)
        names = [f"u{i}" for i in range(n + 1)]
        colors = assign_colors(names)
        assert colors[f"u{n}"] == FALLBACK_COLORS[0]


class TestCollectSamples:
    def test_rejects_unusable_gold_rows(self, tmp_path: Path):
        gens = _write_jsonl(
            tmp_path / "g.jsonl",
            [
                _record(_GOLD_STR, _GOLD_STR),
                _record("not-json", _GOLD_STR),
            ],
        )
        with pytest.raises(ValueError, match="invalid labels"):
            collect_samples(gens)

    def test_max_samples_caps_records_streamed(self, tmp_path: Path):
        # max_samples bounds streamed records, not surviving rows.
        gens = _write_jsonl(
            tmp_path / "g.jsonl",
            [
                _record(_GOLD_STR, _GOLD_STR),
                _record("not-json", _GOLD_STR),
            ],
        )
        assert len(collect_samples(gens, max_samples=1)) == 1
        with pytest.raises(ValueError):
            collect_samples(gens, max_samples=2)


class TestMainPartialFailure:
    @pytest.mark.parametrize(
        "failure", ["empty", "duplicate", "missing", "unknown", "reused", "invalid"]
    )
    def test_invalid_run_aborts_all_figures(self, tmp_path, failure):
        first = _record(_GOLD_STR, _GOLD_STR)
        second = _record('{"k":"b"}', "bad")
        good = _write_jsonl(tmp_path / "good.jsonl", [first, second])
        rows = {
            "empty": [],
            "duplicate": [first, first],
            "missing": [first],
            "unknown": [first, _record("{}", "{}")],
            "reused": [first, second],
            "invalid": [first, dict(second, response=None)],
        }
        bad = _write_jsonl(tmp_path / "bad.jsonl", rows[failure])
        if failure == "reused":
            bad = good
        dest = tmp_path / "figs"
        for model_args in (
            ["--label", f"M={good},{bad}"],
            ["--label", f"A={good}", "--label", f"B={bad}"],
        ):
            assert (
                main(["--reference", str(good), *model_args, "--out-dir", str(dest)])
                == 1
            )
            assert not list(dest.glob("*.png"))

    @pytest.mark.parametrize("fmt", ["raw", "converted", "labeled"])
    def test_original_html_is_shared_by_scoring_and_plotting(self, tmp_path, fmt):
        from significance.scores import build_scores

        # Same original HTML, two distinct gold objects, reversed prediction order.
        a = _record(_GOLD_STR, "{}", "Hello")
        b = _record('{"title":"other"}', "{}", "Hello")

        def original(r):
            if fmt == "raw":
                return {"input": "Hello", "output": json.loads(r["labels"])}
            if fmt == "converted":
                return {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": r["labels"]},
                    ]
                }
            return r

        ref = _write_jsonl(tmp_path / "ref", list(map(original, [a, b])))
        run = _write_jsonl(
            tmp_path / "pred",
            [dict(r, messages=[{"role": "user", "content": "other"}]) for r in (b, a)],
        )
        with pytest.raises(ValueError, match="HTML differs"):
            collect_samples(run, reference=ref)
        chart = collect_samples(run, reference=ref, transformed_input=True)
        scores = build_scores([run], None, ref, transformed_input=True)
        assert [r["reference_index"] for r in scores] == [1, 0]
        assert [r["F1_in"] for r in chart] == [r["f1_in"] for r in scores] == [1, 0]
        assert [r["F1_out"] for r in chart] == [r["f1_out"] for r in scores] == [0, 1]
        assert [r["F1_in"] for r in collect_samples(run)] == [0, 1]

    def test_transformed_input_applies_only_to_named_model(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "depth.viz.stratified_compare.plot_metric", lambda *args: None
        )
        ref = _write_jsonl(tmp_path / "ref", [_record(_GOLD_STR, "{}", "Hello")])
        reader = _write_jsonl(tmp_path / "reader", [_record(_GOLD_STR, "{}", "prompt")])
        other = _write_jsonl(tmp_path / "other", [_record(_GOLD_STR, "{}", "wrong")])
        args = [
            "--reference",
            str(ref),
            "--out-dir",
            str(tmp_path),
            "--label",
            f"Reader={reader}",
            "--transformed-input",
            "Reader",
        ]
        assert main([*args, "--label", f"Base={ref}"]) == 0
        assert main([*args, "--label", f"Base={other}"]) == 1
