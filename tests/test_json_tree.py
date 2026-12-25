"""Unit tests for depth.json_tree."""

from __future__ import annotations

import sys

import pytest

from depth.data import parse_target
from depth.json_tree import (  # noqa: E402
    f1,
    field_paths,
    field_values,
    kv_pairs,
    leaf_values,
    tree_depth_width,
    try_parse,
    value_repr,
)


class TestTryParse:
    def test_valid_json_returns_object_and_true(self):
        assert try_parse('{"a": 1}') == ({"a": 1}, True)

    def test_malformed_json_returns_none_and_false(self):
        assert try_parse("{not json}") == (None, False)

    def test_non_string_returns_none_and_false(self):
        assert try_parse(None) == (None, False)  # ty: ignore[invalid-argument-type]  # intentionally non-str

    def test_valid_json_scalars(self):
        assert try_parse("null") == (None, True)
        assert try_parse("1.5e2") == (150.0, True)
        assert try_parse('"NaN"') == ("NaN", True)

    @pytest.mark.parametrize(
        "token", ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]
    )
    def test_nonfinite_numbers_fail_for_predictions_and_targets(self, token):
        text = f'{{"value": [{token}]}}'
        assert try_parse(text) == (None, False)
        with pytest.raises(ValueError):
            parse_target(text)

    def test_decoder_digit_limit_is_a_prediction_failure(self):
        limit = sys.get_int_max_str_digits()
        if not limit:
            pytest.skip("Python's integer digit limit is disabled")
        text = "[" + "9" * (limit + 1) + "]"
        assert try_parse(text) == (None, False)
        with pytest.raises(ValueError):
            parse_target(text)


class TestFieldPaths:
    def test_dict_keys_are_emitted(self):
        assert field_paths({"a": 1, "b": 2}) == {"$.a", "$.b"}

    def test_nested_dict_paths(self):
        assert field_paths({"a": {"b": 1}}) == {"$.a", "$.a.b"}

    def test_list_indices_are_not_emitted_as_paths(self):
        # List items are traversed but their index paths are not added.
        assert field_paths({"items": [1, 2]}) == {"$.items"}

    def test_list_of_dicts_emits_nested_keys_with_index_prefix(self):
        assert field_paths({"items": [{"x": 1}]}) == {"$.items", "$.items[0].x"}


class TestFieldValues:
    def test_includes_intermediate_and_list_items(self):
        result = field_values({"a": {"b": 1}, "items": [10]})
        assert result["$.a"] == {"b": 1}
        assert result["$.a.b"] == 1
        assert result["$.items"] == [10]
        assert result["$.items[0]"] == 10


class TestLeafValues:
    def test_only_primitive_leaves_are_kept(self):
        result = leaf_values({"a": {"b": 1}, "c": "x"})
        assert result == {"$.a.b": 1, "$.c": "x"}

    def test_list_leaves_use_index_paths(self):
        assert leaf_values({"items": [10, 20]}) == {"$.items[0]": 10, "$.items[1]": 20}


class TestValueRepr:
    def test_distinguishes_int_from_string(self):
        assert value_repr(1) != value_repr("1")

    def test_dict_key_order_is_normalized(self):
        assert value_repr({"a": 1, "b": 2}) == value_repr({"b": 2, "a": 1})

    def test_unserializable_value_falls_back_to_str(self):
        class Weird:
            def __repr__(self):
                return "<weird>"

        assert value_repr(Weird()) == "<weird>"


class TestKvPairs:
    def test_delimiters_in_keys_cannot_create_a_false_leaf_match(self):
        flat = {"a.b": "text", "c[0]": "text"}
        nested = {"a": {"b": "text"}, "c": ["text"]}
        assert kv_pairs(flat).isdisjoint(kv_pairs(nested))
        assert field_paths(flat).isdisjoint(field_paths(nested))
        combined = flat | nested
        assert len(leaf_values(combined)) == 4
        assert len(field_values(combined)) == 6

    def test_pairs_are_path_value_repr(self):
        assert kv_pairs({"a": 1}) == {("$.a", "1")}

    def test_only_typed_leaves_including_array_items(self):
        obj = {"a": {"b": [1, "1", True, None, [], {}]}, "c": {}}
        assert kv_pairs(obj) == {
            ("$.a.b[0]", "1"),
            ("$.a.b[1]", '"1"'),
            ("$.a.b[2]", "true"),
            ("$.a.b[3]", "null"),
        }


class TestF1:
    def test_both_empty_is_one(self):
        assert f1(set(), set()) == 1.0

    def test_one_empty_is_zero(self):
        assert f1({"a"}, set()) == 0.0
        assert f1(set(), {"a"}) == 0.0

    def test_no_overlap_is_zero(self):
        assert f1({"a"}, {"b"}) == 0.0

    def test_perfect_match_is_one(self):
        assert f1({"a", "b"}, {"a", "b"}) == 1.0

    def test_partial_overlap(self):
        # pred={a,b}, gold={b,c}: P=R=1/2 -> F1=1/2
        assert f1({"a", "b"}, {"b", "c"}) == 0.5

    def test_asymmetric_precision_recall(self):
        # P=2/3, R=1 -> F1=0.8 (asymmetric, not 1.0).
        assert f1({"a", "b", "c"}, {"a", "b"}) == 0.8


class TestTreeDepthWidth:
    def test_empty_document_is_zero(self):
        assert tree_depth_width({}) == (0, 0)

    def test_single_view_leaf(self):
        assert tree_depth_width({"pages": [{"view": {"type": "root"}}]}) == (0, 1)

    def test_depth_and_width_from_children(self):
        view = {"children": [{"children": [{}, {}]}, {}]}
        # root -> {node(2children), leaf}; the first child has 2 leaves.
        depth, width = tree_depth_width({"pages": [{"view": view}]})
        assert depth == 2
        assert width == 2

    def test_pages_and_symbols_are_combined(self):
        doc = {
            "pages": [{"view": {"children": [{}]}}],
            "symbols": [{"view": {"children": [{}, {}, {}]}}],
        }
        assert tree_depth_width(doc) == (1, 3)
