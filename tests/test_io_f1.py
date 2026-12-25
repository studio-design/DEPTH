"""Unit tests for depth.metrics.io_f1."""

from __future__ import annotations

import json


from depth.metrics.io_f1 import (  # noqa: E402
    aggregate,
    compute_partition_f1,
    main,
    partition_leaves,
    process_one_sample,
    value_in_html,
)


class TestValueInHtml:
    def test_direct_substring(self):
        html = '<div class="hero">hello world</div>'.lower()
        assert value_in_html("hello", html) is True
        assert value_in_html("hero", html) is True

    def test_case_insensitive(self):
        html = '<div Class="HERO">Hello</div>'.lower()
        assert value_in_html("hero", html) is True
        assert value_in_html("HELLO", html) is True

    def test_strip_unit_px(self):
        html = '<div style="width: 96"></div>'.lower()
        assert value_in_html("96px", html) is True

    def test_strip_unit_percent(self):
        html = '<div style="width: 50"></div>'.lower()
        assert value_in_html("50%", html) is True

    def test_unit_no_match_when_number_absent(self):
        html = '<div style="color: red"></div>'.lower()
        assert value_in_html("96px", html) is False

    def test_color_rgb_to_hex(self):
        html = '<svg fill="#0b3864">'.lower()
        assert value_in_html("rgb(11, 56, 100)", html) is True
        assert value_in_html("rgba(11, 56, 100, 1.0)", html) is True

    def test_color_hex_to_rgb(self):
        html = '<div style="color: rgb(11, 56, 100)"></div>'.lower()
        assert value_in_html("#0b3864", html) is True

    def test_color_hex_to_rgb_no_space(self):
        html = '<div style="color:rgb(255,0,0)"></div>'.lower()
        assert value_in_html("#ff0000", html) is True

    def test_trailing_zero_removed(self):
        html = "value 96 here".lower()
        assert value_in_html("96.0", html) is True

    def test_int_in_html(self):
        html = "the answer is 42 right".lower()
        assert value_in_html(42, html) is True

    def test_float_in_html(self):
        html = "alpha 0.5 here".lower()
        assert value_in_html(0.5, html) is True

    def test_bool_always_false(self):
        html = "this html has true and false words".lower()
        assert value_in_html(True, html) is False
        assert value_in_html(False, html) is False

    def test_none_always_false(self):
        assert value_in_html(None, "anything") is False

    def test_empty_string_false(self):
        assert value_in_html("", "anything") is False
        assert value_in_html("   ", "anything") is False

    def test_not_in_html(self):
        html = "<div>hello</div>".lower()
        assert value_in_html("flex-end", html) is False
        assert value_in_html(9876543210000, html) is False

    def test_non_primitive_type_always_false(self):
        # Appendix D: any non-(str/int/float) type is always not-in-HTML.
        html = "a 1 2".lower()
        assert value_in_html({"a": 1}, html) is False
        assert value_in_html([1, 2], html) is False

    def test_oversized_color_channel(self):
        assert not value_in_html("rgb(" + "1" * 4500 + ", 0, 0)", "#000000")

    def test_color_hex_to_rgba_spaced(self):
        html = "border-color: rgba(11, 56, 100, 1.0)".lower()
        assert value_in_html("#0b3864", html) is True

    def test_color_hex_to_rgba_no_space(self):
        html = "border-color:rgba(11,56,100,1)".lower()
        assert value_in_html("#0b3864", html) is True

    def test_rgba_requires_the_complete_blue_channel(self):
        for html in ("rgba(255,0,100,0.3)", "rgba(255, 0, 100, 0.3)"):
            assert not value_in_html("#ff0001", html)
            assert not value_in_html("#ff000a", html)
            assert value_in_html("#ff0064", html)

    def test_rgba_accepts_whitespace_before_alpha(self):
        assert value_in_html("#ff0001", "rgba(255, 0, 1 , 0.3)")


class TestPartitionLeaves:
    def test_basic_split(self):
        html = "<p>hello</p>".lower()
        leaves = {"$.a": "hello", "$.b": "world"}
        in_set, out_set = partition_leaves(leaves, html)
        assert ("$.a", '"hello"') in in_set
        assert ("$.b", '"world"') in out_set

    def test_all_in(self):
        html = "alpha beta".lower()
        leaves = {"$.x": "alpha", "$.y": "beta"}
        in_set, out_set = partition_leaves(leaves, html)
        assert len(in_set) == 2
        assert len(out_set) == 0

    def test_all_out(self):
        html = "nothing here".lower()
        leaves = {"$.x": "alpha", "$.y": "beta"}
        in_set, out_set = partition_leaves(leaves, html)
        assert len(in_set) == 0
        assert len(out_set) == 2

    def test_bool_goes_to_not_in(self):
        html = "true false".lower()
        leaves = {"$.flag": True}
        in_set, out_set = partition_leaves(leaves, html)
        assert len(in_set) == 0
        assert len(out_set) == 1

    def test_int_and_string_value_have_distinct_reprs(self):
        # Appendix D: type-distinguished reprs keep int 3000 and str "3000" distinct.
        html = "width 3000".lower()
        leaves = {"$.a": 3000, "$.b": "3000"}
        in_set, out_set = partition_leaves(leaves, html)
        assert ("$.a", "3000") in in_set
        assert ("$.b", '"3000"') in in_set
        assert len(in_set) == 2
        assert len(out_set) == 0

    def test_unserializable_value_falls_back_to_str(self):
        # json.dumps failure on a set leaf falls back to str(value).
        html = "1 2".lower()
        leaves = {"$.s": {1, 2}}
        in_set, out_set = partition_leaves(leaves, html)
        assert len(in_set) == 0
        assert ("$.s", str({1, 2})) in out_set


class TestComputePartitionF1:
    def test_perfect_match(self):
        s = {("$.a", '"x"'), ("$.b", "1")}
        p, r, f1 = compute_partition_f1(s, s)
        assert p == 1.0 and r == 1.0 and f1 == 1.0

    def test_both_empty(self):
        p, r, f1 = compute_partition_f1(set(), set())
        assert (p, r, f1) == (1.0, 1.0, 1.0)

    def test_pred_only(self):
        p, r, f1 = compute_partition_f1({("$.a", "1")}, set())
        assert (p, r, f1) == (0.0, 0.0, 0.0)

    def test_gold_only(self):
        p, r, f1 = compute_partition_f1(set(), {("$.a", "1")})
        assert (p, r, f1) == (0.0, 0.0, 0.0)

    def test_no_intersection(self):
        p, r, f1 = compute_partition_f1({("$.a", "1")}, {("$.b", "1")})
        assert (p, r, f1) == (0.0, 0.0, 0.0)

    def test_partial_overlap(self):
        pred = {("$.a", "1"), ("$.b", "2")}
        gold = {("$.a", "1"), ("$.c", "3")}
        p, r, f1 = compute_partition_f1(pred, gold)
        assert p == 0.5
        assert r == 0.5
        assert f1 == 0.5


class TestProcessOneSample:
    def _make_record(self, html: str, label_obj: dict, response: str | dict) -> dict:
        if isinstance(response, dict):
            response = json.dumps(response)
        return {
            "messages": [{"role": "user", "content": html}],
            "labels": json.dumps(label_obj),
            "response": response,
        }

    def test_perfect_match(self):
        html = "the title is hello and width 96"
        gold = {"title": "hello", "width": "96px"}
        record = self._make_record(html, gold, gold)
        out = process_one_sample(record)
        assert out is not None
        assert out["in_input"]["f1"] == 1.0
        assert out["not_in_input"]["f1"] == 1.0
        assert out["gold_in_size"] == 2
        assert out["gold_not_in_size"] == 0

    def test_split_in_vs_not_in(self):
        html = "title hello here"
        # title is present in the HTML; color is absent (completed value)
        gold = {"title": "hello", "color": "#abcdef"}
        record = self._make_record(html, gold, gold)
        out = process_one_sample(record)
        assert out is not None
        assert out["gold_in_size"] == 1
        assert out["gold_not_in_size"] == 1
        assert out["in_input"]["f1"] == 1.0
        assert out["not_in_input"]["f1"] == 1.0

    def test_pred_wrong_on_completion(self):
        html = "title hello here"
        gold = {"title": "hello", "color": "#abcdef"}
        pred = {"title": "hello", "color": "#000000"}  # only the completion is wrong
        record = self._make_record(html, gold, pred)
        out = process_one_sample(record)
        assert out is not None
        assert out["in_input"]["f1"] == 1.0
        assert out["not_in_input"]["f1"] == 0.0

    def test_response_with_think_tag(self):
        html = "the title is hello"
        gold = {"title": "hello"}
        response = "<think>let me reason</think>" + json.dumps(gold)
        record = self._make_record(html, gold, response)
        out = process_one_sample(record)
        assert out is not None
        assert out["in_input"]["f1"] == 1.0

    def test_response_with_code_block(self):
        html = "the title is hello"
        gold = {"title": "hello"}
        response = "```json\n" + json.dumps(gold) + "\n```"
        record = self._make_record(html, gold, response)
        out = process_one_sample(record)
        assert out is not None
        assert out["in_input"]["f1"] == 1.0

    def test_parse_failed(self):
        html = "the title is hello"
        gold = {"title": "hello"}
        record = self._make_record(html, gold, "not json at all")
        out = process_one_sample(record)
        assert out is not None
        assert out["parse_failed"] is True
        assert out["in_input"]["f1"] == 0.0
        assert (
            out["not_in_input"]["f1"] == 1.0
        )  # gold_not_in_size=0 -> both empty -> 1.0

    def test_missing_messages_returns_none(self):
        record = {"labels": json.dumps({"a": 1}), "response": "{}"}
        assert process_one_sample(record) is None

    def test_literal_null_is_a_parse_success_without_predicted_leaves(self):
        record = self._make_record("hello", {"title": "hello"}, "null")
        out = process_one_sample(record)
        assert out is not None and not out["parse_failed"]
        assert out["overall"]["f1"] == 0.0

    def test_nonfinite_numbers_fail_for_both_text_and_structured_json(self):
        for invalid in (
            '{"title":"hello","x":1e400}',
            {"title": "hello", "x": float("nan")},
        ):
            record = self._make_record("hello", {"title": "hello"}, "{}")
            record["response"] = invalid
            out = process_one_sample(record)
            assert out is not None and out["parse_failed"]
            assert out["in_input"]["f1"] == 0.0
            record["labels"] = invalid
            assert process_one_sample(record) is None

    def test_invalid_label_returns_none(self):
        record = {
            "messages": [{"role": "user", "content": "html"}],
            "labels": "not json",
            "response": "{}",
        }
        assert process_one_sample(record) is None

    def test_dict_response_is_used_directly(self):
        html = "the title is hello"
        record = {
            "messages": [{"role": "user", "content": html}],
            "labels": json.dumps({"title": "hello"}),
            "response": {"title": "hello"},
        }
        out = process_one_sample(record)
        assert out is not None
        assert out["parse_failed"] is False
        assert out["in_input"]["f1"] == 1.0

    def test_pred_recursionerror_marks_parse_failed(self, monkeypatch):
        # pred is extracted before gold, so raising on the first call only fails pred.
        import depth.metrics.io_f1 as io_f1

        real_extract = io_f1.extract_leaf_values
        calls = {"n": 0}

        def first_call_raises(obj):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RecursionError
            return real_extract(obj)

        monkeypatch.setattr(io_f1, "extract_leaf_values", first_call_raises)
        gold = {"title": "hello"}
        record = self._make_record("the title is hello", gold, gold)
        out = process_one_sample(record)
        assert out is not None
        assert out["parse_failed"] is True
        assert out["overall"]["f1"] == 0.0

    def test_gold_recursionerror_returns_none(self, monkeypatch):
        import depth.metrics.io_f1 as io_f1

        def boom(_obj):
            raise RecursionError

        monkeypatch.setattr(io_f1, "extract_leaf_values", boom)
        gold = {"title": "hello"}
        record = self._make_record("the title is hello", gold, gold)
        assert process_one_sample(record) is None


class TestAggregate:
    def test_macro_average(self):
        per_sample = [
            {
                "parse_failed": False,
                "gold_in_size": 2,
                "gold_not_in_size": 1,
                "pred_in_size": 2,
                "pred_not_in_size": 1,
                "in_input": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                "not_in_input": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
                "overall": {"precision": 0.8, "recall": 0.8, "f1": 0.8},
            },
            {
                "parse_failed": True,
                "gold_in_size": 4,
                "gold_not_in_size": 0,
                "pred_in_size": 0,
                "pred_not_in_size": 0,
                "in_input": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                "not_in_input": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                "overall": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            },
        ]
        agg = aggregate(per_sample)
        assert agg["num_samples"] == 2
        assert agg["num_parse_failed"] == 1
        assert agg["macro_f1"]["in_input"] == 0.5
        assert agg["macro_f1"]["not_in_input"] == 0.75
        assert agg["average_partition_size"]["gold_in_input"] == 3.0
        assert agg["average_partition_size"]["gold_not_in_input"] == 0.5


class TestMainEndToEnd:
    def test_streaming_main(self, tmp_path, capsys):
        gen_path = tmp_path / "generations.jsonl"
        out_path = tmp_path / "result.json"

        records = [
            {
                "messages": [{"role": "user", "content": "title hello width 96"}],
                "labels": json.dumps({"title": "hello", "color": "#000000"}),
                "response": json.dumps({"title": "hello", "color": "#000000"}),
            },
            {
                "messages": [{"role": "user", "content": "title world"}],
                "labels": json.dumps({"title": "world", "extra": "default"}),
                "response": json.dumps({"title": "world", "extra": "wrong"}),
            },
        ]
        with open(gen_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        rc = main(
            [
                "--allow-partial",
                "--generations",
                str(gen_path),
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        assert out_path.exists()
        result = json.loads(out_path.read_text())
        assert result["num_samples"] == 2
        assert "in_input" in result["macro_f1"]
        assert "not_in_input" in result["macro_f1"]

        captured = capsys.readouterr()
        assert "in_input" in captured.out
        assert "not_in_input" in captured.out

    def test_max_samples(self, tmp_path):
        gen_path = tmp_path / "g.jsonl"
        records = [
            {
                "messages": [{"role": "user", "content": "x"}],
                "labels": json.dumps({"a": i}),
                "response": json.dumps({"a": i}),
            }
            for i in range(5)
        ]
        with open(gen_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        out_path = tmp_path / "out.json"
        rc = main(
            [
                "--generations",
                str(gen_path),
                "--output",
                str(out_path),
                "--allow-partial",
                "--max-samples",
                "2",
            ]
        )
        assert rc == 0
        assert json.loads(out_path.read_text())["num_samples"] == 2

    def test_missing_generations_returns_1(self, tmp_path):
        out_path = tmp_path / "out.json"
        rc = main(
            ["--allow-partial", "--generations", "/no/such", "--output", str(out_path)]
        )
        assert rc == 1

    def test_no_valid_samples_returns_1(self, tmp_path):
        gen_path = tmp_path / "g.jsonl"
        records = [
            {
                "messages": [{"role": "user", "content": "x"}],
                "labels": "not json at all",
                "response": json.dumps({"a": "x"}),
            }
        ] * 3
        with open(gen_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        rc = main(["--allow-partial", "--generations", str(gen_path)])
        assert rc == 1

    def test_verbose_prints_per_sample(self, tmp_path, capsys):
        gen_path = tmp_path / "g.jsonl"
        record = {
            "messages": [{"role": "user", "content": "title hello"}],
            "labels": json.dumps({"title": "hello"}),
            "response": json.dumps({"title": "hello"}),
        }
        with open(gen_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        rc = main(["--allow-partial", "--generations", str(gen_path), "--verbose"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "[0]" in out
        assert "parse_failed=" in out

    def test_malformed_lines_abort_before_writing(self, tmp_path):
        gen_path = tmp_path / "g.jsonl"
        valid = {
            "messages": [{"role": "user", "content": "title hello"}],
            "labels": json.dumps({"title": "hello"}),
            "response": json.dumps({"title": "hello"}),
        }
        with open(gen_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(valid) + "\n")
            f.write("\n")
            f.write("{not valid json\n")
            f.write(json.dumps(valid) + "\n")
        out_path = tmp_path / "out.json"
        rc = main(
            [
                "--allow-partial",
                "--generations",
                str(gen_path),
                "--output",
                str(out_path),
            ]
        )
        assert rc == 1
        assert not out_path.exists()
