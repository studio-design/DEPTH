"""Unit tests for significance.scores."""

from __future__ import annotations

import json

import pytest

from significance import scores  # noqa: E402


def _record(response: str, labels: str, html: str | None = None) -> dict:
    record: dict = {"response": response, "labels": labels}
    if html is not None:
        record["messages"] = [{"role": "user", "content": html}]
    return record


class TestScoreRecord:
    """score_record: PR/TSF/KVF wiring and preprocessing."""

    def test_perfect_match(self):
        r = scores.score_record(_record('{"a": 1, "b": 2}', '{"a": 1, "b": 2}'), None)
        assert r["parse_ok"] == 1
        assert r["tsf"] == 1.0
        assert r["kvf"] == 1.0
        assert r["f1_in"] is None  # no input HTML -> io skipped
        assert r["f1_out"] is None

    def test_parse_failure_scores_zero(self):
        r = scores.score_record(_record("not json", '{"a": 1}'), None)
        assert r["parse_ok"] == 0
        assert r["tsf"] == 0.0
        assert r["kvf"] == 0.0

    def test_code_fence_is_stripped(self):
        r = scores.score_record(_record('```json\n{"a": 1}\n```', '{"a": 1}'), None)
        assert r["parse_ok"] == 1
        assert r["kvf"] == 1.0

    def test_think_prefix_is_stripped(self):
        r = scores.score_record(
            _record('<think>reasoning</think>{"a": 1}', '{"a": 1}'), None
        )
        assert r["parse_ok"] == 1

    def test_unparsable_gold_raises(self):
        with pytest.raises(ValueError, match="unparseable"):
            scores.score_record(_record('{"a": 1}', "not json"), None)

    def test_missing_labels_raises(self):
        with pytest.raises(ValueError, match="no 'labels'"):
            scores.score_record({"response": '{"a": 1}'}, None)

    def test_null_gold_raises(self):
        # A literal JSON null parses fine but is an empty gold; reject it.
        with pytest.raises(ValueError, match="null or unparseable"):
            scores.score_record(_record('{"a": 1}', "null"), None)

    def test_schema_is_independent_of_parse_ok(self):
        import jsonschema

        # Schema forbids additional properties -> a valid-JSON pred fails it.
        validator = jsonschema.Draft7Validator(
            {"type": "object", "additionalProperties": False}
        )
        r = scores.score_record(_record('{"a": 1}', '{"a": 1}'), validator)
        assert r["parse_ok"] == 1
        assert r["schema_ok"] == 0
        bad = scores.score_record(_record("bad", "{}"), validator)
        assert bad["parse_ok"] == bad["schema_ok"] == 0

    def test_pred_recursionerror_falls_back_without_retraversing_gold(
        self, monkeypatch
    ):
        # field_paths raises only for the prediction object; the gold-side result
        # (computed up front) must still be usable so the fallback does not crash.
        from depth.metrics import nest_bench

        real = nest_bench.field_paths

        def fake(obj, *a, **k):
            if obj == {"deep": True}:
                raise RecursionError
            return real(obj, *a, **k)

        monkeypatch.setattr(nest_bench, "field_paths", fake)
        r = scores.score_record(_record('{"deep": true}', '{"a": 1}'), None)
        assert r["tsf"] == 0.0  # pred set empty vs non-empty gold

    def test_io_computed_when_html_present(self):
        r = scores.score_record(
            _record('{"a": 1}', '{"a": 1}', html="<div>1</div>"), None
        )
        assert isinstance(r["f1_in"], float)
        assert isinstance(r["f1_out"], float)


class TestCaseId:
    """case_id: stable, gold-derived, order-independent."""

    def test_same_gold_same_id(self):
        # Canonicalised, so key order in the gold JSON does not matter.
        a = scores.case_id({"labels": '{"a": 1, "b": 2}', "response": "x"})
        b = scores.case_id({"labels": '{"b": 2, "a": 1}', "response": "y"})
        assert a == b

    def test_different_gold_different_id(self):
        assert scores.case_id({"labels": '{"a": 1}'}) != scores.case_id(
            {"labels": '{"a": 2}'}
        )


class TestBuildScores:
    """build_scores: content-based sample ids across generation files."""

    @staticmethod
    def _write(path, records):
        path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )

    def test_original_html_is_matched_by_gold_and_excludes_instructions(self, tmp_path):
        ref = tmp_path / "ref.jsonl"
        pred = tmp_path / "run.jsonl"
        a = _record(
            '{"box":{"x":"yes","y":"wrong"}}', '{"box":{"x":"yes","y":"no"}}', "yes"
        )
        b = _record('{"name":"second"}', '{"name":"second"}', "second")
        a["messages"].insert(0, {"role": "system", "content": "no"})
        self._write(ref, [a, b])
        altered = dict(a, messages=[{"role": "user", "content": "no"}])
        self._write(pred, [b, altered])
        with pytest.raises(ValueError, match="HTML differs"):
            scores.build_scores([pred], None, ref)
        result = scores.build_scores([pred], None, ref, transformed_input=True)[1]
        assert result["kvf"] == 0.5
        assert result["f1_in"] == 1.0
        assert result["f1_out"] == 0.0
        assert result["sample_id"] == scores.case_id(a)
        assert (
            result["reference_index"] == 0
        )  # second row of the run, first in the reference
        assert scores.score_record(a, None)["f1_in"] == 1.0

    def test_missing_html_is_not_filled_from_gold(self, tmp_path):
        ref, pred = tmp_path / "ref", tmp_path / "pred"
        self._write(ref, [_record("{}", "{}", "original")])
        self._write(pred, [_record("{}", "{}")])
        with pytest.raises(ValueError, match="missing input HTML"):
            scores.build_scores([pred], None, ref)

    def test_incomplete_or_ambiguous_reference_is_rejected(self, tmp_path):
        ref = tmp_path / "ref.jsonl"
        pred = tmp_path / "run.jsonl"
        a = _record("{}", '{"k": 1}', "one")
        b = _record("{}", '{"k": 2}', "two")
        self._write(pred, [a])
        for records, message in [
            ([a, a], "duplicate reference"),
            ([b], "unknown reference"),
            ([a, b], "case set differs"),
            ([dict(a, messages=[])], "HTML user message"),
        ]:
            self._write(ref, records)
            with pytest.raises(ValueError, match=message):
                scores.build_scores([pred], None, ref)

    def test_invalid_row_is_rejected(self, tmp_path):
        path = tmp_path / "run.jsonl"
        path.write_text("broken\n")
        with pytest.raises(ValueError, match="invalid JSON"):
            scores.build_scores([path], None)

    def test_content_ids_and_gen_id(self, tmp_path):
        path = tmp_path / "generations.jsonl"
        self._write(
            path,
            [
                _record('{"a": 1}', '{"a": 1}', "sample"),
                _record('{"a": 2}', '{"a": 2}', "sample"),
            ],
        )
        rows = scores.build_scores([path], None)
        ids = [r["sample_id"] for r in rows]
        assert all(i.startswith("case_") for i in ids)
        assert len(set(ids)) == 2  # distinct golds -> distinct ids
        assert all(r["gen_id"] == 0 for r in rows)

    def test_reordered_rows_keep_id_score_binding(self, tmp_path):
        # A correct record (kvf 1.0) and a wrong one (kvf 0.0); reordering the
        # rows must not swap which id gets which score.
        good = _record('{"a": 1}', '{"a": 1}', "sample")
        bad = _record('{"a": 99}', '{"a": 2}', "sample")
        p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        self._write(p1, [good, bad])
        self._write(p2, [bad, good])  # reversed order

        def by_id(rows):
            return {r["sample_id"]: r["kvf"] for r in rows}

        m1 = by_id(scores.build_scores([p1], None))
        m2 = by_id(scores.build_scores([p2], None))
        assert m1 == m2  # id -> score is content-bound, not position-bound
        assert m1[scores.case_id(good)] == 1.0
        assert m1[scores.case_id(bad)] == 0.0

    def test_duplicate_gold_is_rejected(self, tmp_path):
        path = tmp_path / "dup.jsonl"
        self._write(
            path,
            [
                _record('{"a": 1}', '{"a": 1}', "sample"),
                _record('{"a": 9}', '{"a": 1}', "sample"),  # identical gold
            ],
        )
        with pytest.raises(ValueError, match="duplicate case id"):
            scores.build_scores([path], None)

    def test_multi_generation_shares_ids_with_per_file_reset(self, tmp_path):
        # Two generation files over the same cases -> gen_id 0 and 1, same ids
        # (the per-file `seen` set must reset, so gen 1 is not a duplicate).
        recs = [
            _record('{"a": 1}', '{"a": 1}', "sample"),
            _record('{"a": 2}', '{"a": 2}', "sample"),
        ]
        p0, p1 = tmp_path / "iter1.jsonl", tmp_path / "iter2.jsonl"
        self._write(p0, recs)
        self._write(p1, recs)
        rows = scores.build_scores([p0, p1], None)
        assert sorted(r["gen_id"] for r in rows) == [0, 0, 1, 1]
        by_gen = {0: set(), 1: set()}
        for r in rows:
            by_gen[r["gen_id"]].add(r["sample_id"])
        assert by_gen[0] == by_gen[1]  # same case ids across generations


class TestMain:
    """scores.main: the CLI entry point."""

    def test_cli_summary_has_six_metrics_with_schema(self, tmp_path, capsys):
        gen = tmp_path / "generations.jsonl"
        schema = tmp_path / "schema.json"
        schema.write_text('{"type":"object","required":["title"]}')
        r = _record('{"other":"xyz"}', '{"title":"abc"}', "abc")
        gen.write_text(json.dumps(r))
        rc = scores.main(
            [
                "--system-id",
                "model",
                "--generations",
                str(gen),
                "--reference",
                str(gen),
                "--schema",
                str(schema),
            ]
        )
        assert rc == 0
        assert json.loads(capsys.readouterr().out) == {
            "system": "model",
            "sections": 1,
            "generations_per_section": 1,
            "pr": 1,
            "sv": 0,
            "tsf": 0,
            "kvf": 0,
            "f1_in": 0,
            "f1_out": 0,
        }

    def test_happy_path_writes_output(self, tmp_path):
        gen = tmp_path / "generations.jsonl"
        gen.write_text(
            json.dumps(_record('{"a": 1}', '{"a": 1}', "sample")) + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "scores" / "sys.jsonl"
        rc = scores.main(
            [
                "--system-id",
                "sys",
                "--generations",
                str(gen),
                "--allow-partial",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        assert out.exists()
        assert len(out.read_text().splitlines()) == 1

    def test_empty_generations_returns_1(self, tmp_path):
        gen = tmp_path / "empty.jsonl"
        gen.write_text("", encoding="utf-8")
        rc = scores.main(
            [
                "--system-id",
                "sys",
                "--generations",
                str(gen),
                "--allow-partial",
                "--out",
                str(tmp_path / "o.jsonl"),
            ]
        )
        assert rc == 1

    def test_missing_generations_file_aborts(self, tmp_path):
        assert (
            scores.main(
                [
                    "--system-id",
                    "sys",
                    "--allow-partial",
                    "--generations",
                    str(tmp_path / "nope.jsonl"),
                ]
            )
            == 1
        )

    def test_coverage_requires_explicit_choice_and_html_is_required(self, tmp_path):
        path = tmp_path / "run.jsonl"
        out = tmp_path / "scores.jsonl"
        path.write_text(json.dumps(_record("{}", "{}")))
        argv = ["--system-id", "model", "--generations", str(path), "--out", str(out)]
        with pytest.raises(SystemExit) as exc:
            scores.main(argv)
        assert exc.value.code == 2
        assert scores.main([*argv, "--allow-partial"]) == 1
        assert not out.exists()


def test_same_generation_file_cannot_count_twice(tmp_path):
    run = tmp_path / "run.jsonl"
    run.write_text(json.dumps(_record("{}", "{}", "example")))
    with pytest.raises(ValueError, match="Repeated generation file"):
        scores.build_scores([run, run], None)


def test_empty_output_is_a_failed_parse_but_missing_response_is_invalid():
    assert scores.score_record({"labels": "{}", "response": ""}, None)["parse_ok"] == 0
    with pytest.raises(ValueError, match="response"):
        scores.score_record({"labels": "{}"}, None)


def test_validator_failure_does_not_count_as_invalid_json():
    class TooDeep:
        def is_valid(self, obj):
            raise RecursionError

    with pytest.raises(RecursionError):
        scores.score_record(_record('{"a":1}', '{"a":1}', "1"), TooDeep())


@pytest.mark.parametrize("value", ["NaN", "1e400", "9" * 4500])
def test_invalid_prediction_never_counts_as_a_parse_or_schema_success(value):
    import jsonschema

    metrics = scores.score_record(
        _record(value, '{"value":1}', "1"), jsonschema.Draft202012Validator({})
    )
    assert metrics["parse_ok"] == metrics["schema_ok"] == metrics["kvf"] == 0
