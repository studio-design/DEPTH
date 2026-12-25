"""Unit tests for the DEPTH reward modules depth.reward.kv_f1, ablation, plugin."""

from __future__ import annotations

import asyncio
import json
import sys
from unittest.mock import MagicMock

import pytest

from depth.reward.ablation import (  # noqa: E402
    compute_format_reward,
    compute_path_similarity,
    extract_all_paths,
    extract_paths,
    get_node_signature,
    jaccard_multiset,
)
from depth.reward.kv_f1 import compute_kv_f1  # noqa: E402
from depth.reward.plugin import (  # noqa: E402
    DEFAULT_W1,
    DEFAULT_W2,
    DEFAULT_W3,
    DEFAULT_WINDOW_SIZE,
    _log_composite_metrics,
    compute_composite_reward,
)

# Leaf extraction is shared and tested in tests/test_json_tree.py.


# R_format (gate)
class TestComputeFormatReward:
    def test_full_success(self):
        reward, obj = compute_format_reward('<think>analysis</think>\n{"a": 1}')
        assert reward == 1.0
        assert obj == {"a": 1}

    def test_parse_ok_no_thinking(self):
        reward, obj = compute_format_reward('{"a": 1}')
        assert reward == 0.5
        assert obj == {"a": 1}

    def test_parse_fail(self):
        reward, obj = compute_format_reward("<think>x</think>\nnot json")
        assert reward == 0.0
        assert obj is None

    @pytest.mark.parametrize("token", ["NaN", "Infinity", "-1e400"])
    def test_nonfinite_value_prevents_partial_reward(self, token):
        prediction = f'{{"a": 1, "b": {token}}}'
        assert compute_format_reward(prediction) == (0.0, None)
        assert compute_composite_reward(prediction, '{"a": 1}')[0] == 0.0
        with pytest.raises(ValueError):
            compute_composite_reward("{}", prediction)

    def test_literal_null_follows_the_empty_leaf_convention(self):
        assert compute_format_reward("null") == (0.5, None)
        assert compute_composite_reward("null", "{}")[0] == compute_kv_f1(None, {})
        assert compute_composite_reward("null", '{"a": 1}')[0] == 0.0
        assert compute_composite_reward("broken", "{}")[0] == 0.0

    def test_returns_parsed_object(self):
        # The parsed object is returned so downstream rewards avoid re-parsing.
        _, obj = compute_format_reward('<think>ok</think>\n{"key": [1, 2]}')
        assert obj == {"key": [1, 2]}


# R_kv (leaf-pair F1)
class TestComputeKvF1:
    def test_perfect_match(self):
        obj = {"a": 1, "b": "x"}
        assert compute_kv_f1(obj, obj) == 1.0

    def test_nested_perfect_match(self):
        obj = {"a": {"b": 1, "c": 2}, "d": [10, 20]}
        assert compute_kv_f1(obj, obj) == 1.0

    def test_no_overlap(self):
        assert compute_kv_f1({"x": 1}, {"y": 2}) == 0.0

    def test_partial_match(self):
        # a matches, b does not: P=R=1/2 -> F1=0.5.
        assert compute_kv_f1({"a": 1, "b": 99}, {"a": 1, "b": 2}) == pytest.approx(0.5)

    def test_nested_partial_match(self):
        # Leaf-only: $.a.b matches, $.a.c does not; no intermediate double-counting.
        f1 = compute_kv_f1({"a": {"b": 1, "c": 99}}, {"a": {"b": 1, "c": 2}})
        assert f1 == pytest.approx(0.5)

    def test_extra_keys_reduce_precision(self):
        # recall=1.0, precision=2/3.
        f1 = compute_kv_f1({"a": 1, "b": 2, "extra": 999}, {"a": 1, "b": 2})
        assert 0.7 < f1 < 0.9

    def test_missing_keys_reduce_recall(self):
        # recall=1/2, precision=1.0 -> F1=2/3.
        assert compute_kv_f1({"a": 1}, {"a": 1, "b": 2}) == pytest.approx(2 / 3)

    def test_both_empty(self):
        assert compute_kv_f1({}, {}) == 1.0

    def test_pred_empty_gold_not(self):
        assert compute_kv_f1({}, {"a": 1}) == 0.0

    def test_gold_empty_pred_not(self):
        assert compute_kv_f1({"a": 1}, {}) == 0.0

    def test_bool_int_distinguished(self):
        # value_repr normalization distinguishes bool/int at the type level
        # (raw values match since True == 1; matches paper Appendix D / KVF metric).
        assert compute_kv_f1({"a": True}, {"a": 1}) == 0.0

    def test_int_str_distinguished(self):
        # Integer 3000 and string "3000" are distinct (Appendix D).
        assert compute_kv_f1({"a": 3000}, {"a": "3000"}) == 0.0

    def test_kv_f1_one_implies_tsf_one(self):
        # Grounds the paper invariant R_kv=1 => TSF=1 under the assumptions in Section 4.2.
        d = {"a": {"b": 1, "c": [10, 20]}, "d": "x"}
        assert compute_kv_f1(d, d) == 1.0
        altered = {"a": {"b": 1, "c": [10, 99]}, "d": "x"}
        assert compute_kv_f1(altered, d) < 1.0

    def test_recursion_error_returns_zero(self, monkeypatch):
        # A recursion failure during leaf extraction yields zero reward.
        import depth.reward.kv_f1 as kv_f1_mod

        def _raise(*args, **kwargs):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(kv_f1_mod, "kv_pairs", _raise)
        assert compute_kv_f1({"a": 1}, {"a": 1}) == 0.0


class TestComputeKvF1ScalarRootEdge:
    """Scalar roots have no leaves. They score zero against a nonempty
    reference but receive the empty-set F1 of 1.0 against an empty one.
    """

    def test_both_scalars_is_one(self):
        assert compute_kv_f1(5, 6) == 1.0

    def test_both_none_is_one(self):
        assert compute_kv_f1(None, None) == 1.0

    def test_scalar_pred_against_real_gold_is_zero(self):
        assert compute_kv_f1(5, {"a": 1}) == 0.0
        assert compute_kv_f1("not-an-object", {"a": 1}) == 0.0
        assert compute_kv_f1(None, {"a": 1}) == 0.0

    def test_scalar_pred_against_empty_gold_is_spurious_one(self):
        assert compute_kv_f1(5, {}) == 1.0
        assert compute_kv_f1(5, {"pages": [], "symbols": []}) == 1.0

    def test_list_root_is_compared_by_leaves(self):
        # A list root has leaves ("$[i]" paths), unlike a scalar.
        assert compute_kv_f1([1, 2], [1, 2]) == 1.0
        assert compute_kv_f1([1, 2], [1, 3]) == pytest.approx(0.5)


# R_path (structural Jaccard, auxiliary)
class TestJaccard:
    def test_jaccard_identical(self):
        a = ["x", "x/y", "x/z"]
        assert jaccard_multiset(a, a) == 1.0

    def test_jaccard_no_overlap(self):
        assert jaccard_multiset(["a"], ["b"]) == 0.0

    def test_jaccard_partial(self):
        # intersection=2, union=4 -> 0.5.
        assert jaccard_multiset(["x", "y", "z"], ["x", "y", "w"]) == 0.5

    def test_jaccard_empty(self):
        assert jaccard_multiset([], []) == 0.0

    def test_extract_all_paths_site_dom(self):
        obj = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [
                            {"content": {"type": "text"}},
                            {"content": {"type": "image"}},
                        ],
                    }
                }
            ]
        }
        paths = extract_all_paths(obj)
        assert len(paths) > 0
        assert any("box" in p for p in paths)
        assert any("text" in p for p in paths)

    def test_symbols_view_is_traversed(self):
        # Both pages and symbols contribute paths.
        obj = {"symbols": [{"view": {"content": {"type": "icon"}, "children": []}}]}
        paths = extract_all_paths(obj)
        assert paths == ["sym0/icon"]


class TestEmptySetAsymmetry:
    """jaccard_multiset and compute_path_similarity disagree on the empty case:
    a raw empty multiset Jaccard is 0.0, but R_path treats two structureless
    docs as a perfect match (1.0) via its both-empty short-circuit."""

    def test_jaccard_empty_vs_path_similarity_empty(self):
        assert jaccard_multiset([], []) == 0.0
        assert compute_path_similarity({}, {}) == 1.0


class TestGetNodeSignature:
    """Signature precedence is content.type, child count, reference type, then empty."""

    def test_content_type_wins(self):
        assert get_node_signature({"content": {"type": "box"}}) == "box"

    def test_child_count_when_no_content(self):
        assert get_node_signature({"children": [{}, {}, {}]}) == "node(3)"

    def test_ref_type_fallback(self):
        assert get_node_signature({"type": "component"}) == "ref:component"

    def test_empty_node(self):
        assert get_node_signature({}) == "empty"


class TestExtractPaths:
    """Reproduce sibling indexing in the structural reward ablations."""

    def test_siblings_sharing_signature_are_indexed(self):
        node = {
            "content": {"type": "box"},
            "children": [
                {"content": {"type": "text"}},
                {"content": {"type": "text"}},
            ],
        }
        paths = extract_paths(node)
        assert "box/text#1" in paths
        assert "box/text#2" in paths

    def test_grandchildren_are_descended(self):
        node = {
            "content": {"type": "box"},
            "children": [
                {
                    "content": {"type": "text"},
                    "children": [{"content": {"type": "leaf"}}],
                },
                {"content": {"type": "text"}},
            ],
        }
        paths = extract_paths(node)
        assert "box/text#1/leaf" in paths

    def test_duplicate_paths_at_depth_two_and_indices_at_depth_three(self):
        text = {"content": {"type": "text"}}
        item = {"content": {"type": "item"}, "children": [text, text]}
        group = {"content": {"type": "group"}, "children": [item, item]}
        view = {"content": {"type": "box"}, "children": [group]}
        paths = extract_all_paths({"pages": [{"view": view}]})
        assert paths.count("page0/box/group/item") == 2
        assert paths.count("page0/box/group/item/text#1") == 2
        assert paths.count("page0/box/group/item/text#2") == 2


class TestComputePathSimilarity:
    def test_single_child_does_not_match_numbered_siblings(self):
        text = {"content": {"type": "text"}}
        one = {"content": {"type": "box"}, "children": [text]}
        two = {"content": {"type": "box"}, "children": [text, text]}
        # Only the view matches. The union also includes text, text#1 and text#2.
        gold = {"symbols": [{"view": two}]}
        pred = {"symbols": [{"view": one}]}
        assert compute_path_similarity(pred, gold) == 0.25

    def test_identical_site_dom(self):
        obj = {"pages": [{"view": {"content": {"type": "box"}, "children": []}}]}
        assert compute_path_similarity(obj, obj) == 1.0

    def test_same_structure_different_values(self):
        # R_path is value-independent (Appendix A): same signatures, differing leaves -> 1.0.
        a = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box", "text": "hello", "w": 100},
                        "children": [{"content": {"type": "text", "text": "foo"}}],
                    }
                }
            ]
        }
        b = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box", "text": "goodbye", "w": 999},
                        "children": [{"content": {"type": "text", "text": "bar"}}],
                    }
                }
            ]
        }
        assert compute_path_similarity(a, b) == 1.0

    def test_partial_overlap(self):
        pred = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [
                            {"content": {"type": "text"}},
                            {"content": {"type": "image"}},
                        ],
                    }
                }
            ]
        }
        gold = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [
                            {"content": {"type": "text"}},
                            {"content": {"type": "button"}},
                        ],
                    }
                }
            ]
        }
        assert 0.3 < compute_path_similarity(pred, gold) < 1.0

    def test_empty_objects(self):
        assert compute_path_similarity({}, {}) == 1.0

    def test_no_pages_or_symbols(self):
        # No pages/symbols -> no paths on one side -> 0.0.
        gold = {"pages": [{"view": {"content": {"type": "box"}, "children": []}}]}
        assert compute_path_similarity({"a": 1}, gold) == 0.0

    def test_symmetry(self):
        a = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [{"content": {"type": "text"}}],
                    }
                }
            ]
        }
        b = {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [{"content": {"type": "image"}}],
                    }
                }
            ]
        }
        assert compute_path_similarity(a, b) == compute_path_similarity(b, a)


class TestComputeCompositeReward:
    # SiteDOM sample so R_path can extract signature paths.
    _SITE_DOM = json.dumps(
        {
            "pages": [
                {
                    "view": {
                        "content": {"type": "box"},
                        "children": [
                            {"content": {"type": "text"}},
                            {"content": {"type": "image"}},
                        ],
                    }
                }
            ],
        }
    )

    def test_perfect_match_site_dom(self):
        completion = f"<think>ok</think>\n{self._SITE_DOM}"
        reward, sub = compute_composite_reward(completion, self._SITE_DOM)
        assert reward == pytest.approx(1.0)
        assert sub["r_format"] == 1.0
        assert sub["r_kv"] == 1.0
        assert sub["r_path"] == 1.0

    def test_parse_fail(self):
        reward, sub = compute_composite_reward(
            "<think>x</think>\nnot json", self._SITE_DOM
        )
        assert reward == 0.0
        assert sub["r_format"] == 0.0

    def test_no_thinking_tags(self):
        reward, sub = compute_composite_reward(self._SITE_DOM, self._SITE_DOM)
        # r_format=0.5, r_path=1.0, r_kv=1.0; R = w1*R_format + w2*R_path + w3*R_kv
        expected = DEFAULT_W1 * 0.5 + DEFAULT_W2 * 1.0 + DEFAULT_W3 * 1.0
        assert reward == pytest.approx(expected)

    def test_default_weights_are_kv_only(self):
        assert (DEFAULT_W1, DEFAULT_W2, DEFAULT_W3) == (0.0, 0.0, 1.0)

    def test_default_reward_equals_kv_f1(self):
        # Perfect format and structure receive zero weight in the default reward.
        gold = '{"a": 1, "b": 2}'
        completion = '<think>ok</think>\n{"a": 1}'  # full format (1.0), partial kv
        reward, sub = compute_composite_reward(completion, gold)
        assert sub["r_format"] == 1.0  # <think> + valid JSON
        assert sub["r_path"] == 1.0  # both sides have no pages/symbols -> empty/empty
        assert reward == pytest.approx(sub["r_kv"])
        assert reward == pytest.approx(2 / 3)

    def test_gt_parse_fail(self):
        for completion in [self._SITE_DOM, "bad response"]:
            with pytest.raises(ValueError):
                compute_composite_reward(completion, "not valid json")

    def test_partial_structure_match(self):
        pred = json.dumps(
            {
                "pages": [
                    {
                        "view": {
                            "content": {"type": "box"},
                            "children": [
                                {"content": {"type": "text"}},
                                {"content": {"type": "button"}},  # image -> button
                            ],
                        }
                    }
                ],
            }
        )
        completion = f"<think>ok</think>\n{pred}"
        _, sub = compute_composite_reward(completion, self._SITE_DOM)
        assert sub["r_format"] == 1.0
        assert 0.3 < sub["r_path"] < 1.0


@pytest.fixture
def reward_instance(monkeypatch):
    return _reload_with_weights(monkeypatch, "0", "0", "1")


class TestJsonKvF1RewardCall:
    @pytest.mark.parametrize(
        "override",
        [{"vllm_server_pass_dataset": True}, {"multi_turn_scheduler": "custom"}],
    )
    def test_prevent_sending_solutions_to_rollout(self, reward_instance, override):
        from types import SimpleNamespace

        with pytest.raises(ValueError, match="keep solution on the trainer"):
            type(reward_instance)(args=SimpleNamespace(**override))

    @pytest.mark.parametrize(
        "weights",
        [
            ("0", "0", "1"),
            ("0", "1", "0"),
            ("0", "1", "1"),
            ("1", "0", "1"),
            ("1", "1", "0"),
            ("1", "1", "1"),
        ],
    )
    def test_repeated_html_uses_each_solution(self, monkeypatch, tmp_path, weights):
        from depth.data.download import convert_to_messages_format

        # Two labels for one HTML. The tree signatures and leaf values differ.
        targets = [
            json.dumps({"pages": [{"view": {"content": {"type": kind}}}]})
            for kind in ("text", "image")
        ]
        train = tmp_path / "train.jsonl"
        train.write_text(
            "\n".join(json.dumps({"input": "same", "output": gold}) for gold in targets)
        )
        convert_to_messages_format(train)
        rows = [json.loads(line) for line in train.read_text().splitlines()]
        # The plugin must not open a dataset, even if the obsolete variable is set.
        monkeypatch.setenv("REWARD_DATASET_PATH", str(tmp_path / "missing"))
        plugin = _reload_with_weights(monkeypatch, *weights)
        # Repeat each input eight times and interleave groups out of file order.
        order = [1, 0, 0, 1] * 4
        solutions = [rows[i]["solution"] for i in order]
        responses = [f"<think>ok</think>{targets[i]}" for i in order]
        messages = [
            [
                {"role": "user", "content": "same"},
                {"role": "assistant", "content": response},
            ]
            for response in responses
        ]
        rewards = asyncio.run(plugin(responses, solution=solutions, messages=messages))
        assert rewards == pytest.approx([1.0] * len(order))
        swapped = [targets[1 - i] for i in order]
        wrong = asyncio.run(plugin(responses, solution=swapped, messages=messages))
        assert all(score < 1 for score in wrong)

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            [],
            ["{}"],
            ["{}"] * 3,
            "{}",
            ["{}", None],
            ["{}", "invalid"],
            ["{}", "null"],
            ["{}", 1],
            ["{}", ""],
            ["{}", '{"x":NaN}'],
        ],
    )
    def test_missing_or_invalid_solution_rejects_whole_batch(
        self, reward_instance, bad
    ):
        with pytest.raises(ValueError, match="solution"):
            asyncio.run(
                reward_instance(
                    ["{}", "bad output"],
                    solution=bad,
                    messages=[[{"role": "user", "content": "same"}]] * 2,
                )
            )
        assert not reward_instance._step_window

    def test_no_lookup_fallback(self, reward_instance):
        with pytest.raises(ValueError, match="solution"):
            asyncio.run(
                reward_instance(
                    ["{}"], messages=[[{"role": "user", "content": "same"}]]
                )
            )

    def test_format_only_does_not_need_a_solution(self, monkeypatch):
        reward = _reload_with_weights(monkeypatch, "1", "0", "0")
        assert asyncio.run(reward(["{}", "broken"])) == [0.5, 0.0]

    def test_empty_batch(self, reward_instance):
        assert asyncio.run(reward_instance([])) == []

    def test_over_nested_prediction_only_zeroes_its_own_reward(self, reward_instance):
        depth = sys.getrecursionlimit() + 10
        deep = "[" * depth + "]" * depth
        gold = '{"a":1}'
        assert asyncio.run(reward_instance([deep, gold], solution=[gold, gold])) == [
            0.0,
            1.0,
        ]
        assert compute_format_reward(deep) == (0.0, None)
        with pytest.raises(ValueError, match="Invalid solution at batch index 0"):
            asyncio.run(reward_instance([deep], solution=[deep]))

    def test_batch_mixed(self, reward_instance):
        gt = '{"a": 1, "b": 2}'
        completions = [
            "not json",  # parse fail -> 0.0
            '{"a": 1}',  # valid JSON, partial kv (missing b) -> R_kv = 2/3
            f"<think>x</think>\n{gt}",  # perfect -> 1.0
        ]
        scores = asyncio.run(reward_instance(completions, solution=[gt] * 3))
        assert len(scores) == 3
        assert scores[0] == pytest.approx(0.0)
        assert scores[2] == pytest.approx(1.0)
        assert 0.0 < scores[1] < 1.0


class TestStepWindowAndLogging:
    """composite/step/* uses a bounded sliding window; composite/batch/* is per-call."""

    def test_window_is_bounded_deque(self, reward_instance):
        from collections import deque

        assert isinstance(reward_instance._step_window, deque)
        assert reward_instance._step_window.maxlen == DEFAULT_WINDOW_SIZE
        assert not hasattr(reward_instance, "_seen_prompt_ids")
        assert not hasattr(reward_instance, "_step_sub_rewards")

    def test_window_accumulates_across_calls_with_disjoint_prompts(
        self, reward_instance
    ):
        # Disjoint prompt_ids across micro-batches must not reset the window.
        completions = ['<think>ok</think>\n{"a": 1}']
        asyncio.run(
            reward_instance(completions, solution=['{"a":1}'], prompt_id=["pA"])
        )
        assert len(reward_instance._step_window) == 1
        asyncio.run(
            reward_instance(completions, solution=['{"a":2}'], prompt_id=["pB"])
        )
        assert len(reward_instance._step_window) == 2

    def test_window_respects_maxlen(self, reward_instance):
        from collections import deque

        reward_instance._step_window = deque(maxlen=3)
        completions = ['<think>ok</think>\n{"a": 1}']
        for i in range(5):
            asyncio.run(
                reward_instance(completions, solution=['{"a":1}'], prompt_id=[f"p{i}"])
            )
        assert len(reward_instance._step_window) == 3

    def test_both_metric_groups_logged(self, monkeypatch, reward_instance):
        logged_keys: list[str] = []

        fake_wandb = MagicMock()
        fake_wandb.run = type("FakeRun", (), {})()
        fake_wandb.log = lambda metrics, commit=False: logged_keys.extend(
            metrics.keys()
        )  # noqa: ARG005
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

        completions = ['<think>ok</think>\n{"a": 1}']
        asyncio.run(
            reward_instance(completions, solution=['{"a":1}'], prompt_id=["p1"])
        )

        for prefix in ("composite/batch", "composite/step"):
            for suffix in (
                "r_format_mean",
                "r_kv_mean",
                "r_path_mean",
                "parse_fail_rate",
            ):
                assert f"{prefix}/{suffix}" in logged_keys


class TestLogCompositeMetrics:
    """W&B logging with and without an active run."""

    _SUB = [{"r_format": 0.5, "r_path": 0.0, "r_kv": 1.0}]

    def test_no_wandb_is_silent(self, monkeypatch):
        # sys.modules[...]=None makes the import raise, simulating wandb absent.
        monkeypatch.setitem(sys.modules, "wandb", None)
        _log_composite_metrics(self._SUB, prefix="composite/batch")

    def test_empty_sub_rewards_logs_nothing(self, monkeypatch):
        # Empty input short-circuits before wandb.log even with a live run.
        fake_wandb = MagicMock()
        fake_wandb.run = type("FakeRun", (), {})()
        logged_keys: list[str] = []
        fake_wandb.log = lambda metrics, commit=False: logged_keys.extend(
            metrics.keys()
        )  # noqa: ARG005
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
        _log_composite_metrics([], prefix="composite/step")
        assert logged_keys == []


def _reload_with_weights(monkeypatch, w1: str, w2: str, w3: str):
    fake_swift_rewards = MagicMock()
    fake_swift_rewards.AsyncORM = type("AsyncORM", (), {})
    fake_swift_rewards.orms = {}
    monkeypatch.setitem(sys.modules, "swift.rewards", fake_swift_rewards)
    monkeypatch.setenv("REWARD_W1", w1)
    monkeypatch.setenv("REWARD_W2", w2)
    monkeypatch.setenv("REWARD_W3", w3)
    import importlib

    import depth.reward.plugin as plugin

    importlib.reload(plugin)
    return plugin.JsonKvF1Reward()


class TestWeightNormalization:
    def test_weights_already_sum_to_one(self, monkeypatch):
        inst = _reload_with_weights(monkeypatch, "0.3", "0.3", "0.4")
        assert (inst.w1, inst.w2, inst.w3) == pytest.approx((0.3, 0.3, 0.4))

    def test_weights_normalized_when_not_one(self, monkeypatch):
        inst = _reload_with_weights(monkeypatch, "1.0", "2.0", "2.0")
        assert (inst.w1, inst.w2, inst.w3) == pytest.approx((0.2, 0.4, 0.4))
        assert inst.w1 + inst.w2 + inst.w3 == pytest.approx(1.0)

    def test_nonpositive_weight_sum_falls_back_to_defaults(self, monkeypatch):
        # Invalid weight sums restore the default leaf-only reward.
        inst = _reload_with_weights(monkeypatch, "0.0", "0.0", "0.0")
        assert (inst.w1, inst.w2, inst.w3) == (DEFAULT_W1, DEFAULT_W2, DEFAULT_W3)


def test_reward_does_not_accept_a_flat_key_for_a_nested_leaf():
    assert compute_kv_f1({"a.b": 1}, {"a": {"b": 1}}) == 0.0


def test_train_script_supplies_row_solutions_and_preserves_sources(tmp_path):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in ("train.sh", "setup_env.sh"):
        shutil.copy(root / "scripts" / script, scripts)
    config = "configs/grpo/qwen3_5_4b.yaml"
    (tmp_path / config).parent.mkdir(parents=True)
    shutil.copy(root / config, tmp_path / config)
    dataset = tmp_path / "datasets/train.jsonl"
    dataset.parent.mkdir()
    dataset.write_text(json.dumps({"input": "html", "output": {"a": 1}}))
    custom = tmp_path / "custom.jsonl"
    custom.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "html"},
                    {"role": "assistant", "content": '{"a":2}'},
                ]
            }
        )
    )
    monitor = tmp_path / "nvidia-smi"
    monitor.write_text("#!/bin/sh\nfor i in 0 1 2 3 4 5 6 7; do echo GPU $i; done\n")
    monitor.chmod(0o755)
    swift = tmp_path / "swift"
    swift.write_text("""#!/usr/bin/env python
import argparse, json, os, sys, yaml
from pathlib import Path
assert not any(arg.split("=")[0] == "--dataset" for arg in sys.argv)
settings = yaml.safe_load(Path(sys.argv[sys.argv.index("--config")+1]).read_text())
# Reproduce Swift 4.0.3's precedence: YAML options are appended after the CLI.
args = sys.argv[2:]
parser = argparse.ArgumentParser()
for key in ("model", "output_dir", "max_steps", "learning_rate", "num_train_epochs"):
    parser.add_argument("--" + key, "--" + key.replace("_", "-"))
    if key in settings:
        args.extend(["--" + key, str(settings[key])])
effective = vars(parser.parse_known_args(args)[0])
effective["workers"] = os.getenv("NPROC_PER_NODE")
prompt_file = Path(sys.argv[sys.argv.index("--system") + 1])
assert prompt_file.suffix == ".txt" and prompt_file.parent.stat().st_mode & 0o077 == 0
effective["prompt"] = prompt_file.read_text()
assert effective["prompt"] not in sys.argv
Path("effective.json").write_text(json.dumps(effective))
if os.getenv("ARTIFACT_DIR"):
    (Path(effective["output_dir"]) / "v1-run").mkdir(parents=True)
row = json.loads(Path(settings["dataset"]).read_text())
if sys.argv[1] == "rlhf":
    assert settings["vllm_server_pass_dataset"] is False
    assert settings["log_completions"] is False
    assert row["messages"][-1]["content"] == row["solution"]
gold = json.loads(row["messages"][-1]["content"])
Path("args.json").write_text(json.dumps([sys.argv[1:], gold]))
""")
    swift.chmod(0o755)

    def run(*args, skip_download=True, **env):
        return subprocess.run(
            [
                shutil.which("bash") or "bash",
                "scripts/train.sh",
                *(["--skip-download"] if skip_download else []),
                config,
                *args,
            ],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "PATH": os.pathsep.join(
                    [
                        str(tmp_path),
                        str(Path(sys.executable).parent),
                        "/usr/bin",
                        "/bin",
                    ]
                ),
                "PYTHONPATH": str(root / "src"),
                "CUDA_VISIBLE_DEVICES": "4,5,6,7",
                **env,
            },
            capture_output=True,
            text=True,
        )

    record = tmp_path / "args.json"
    missing = run()
    assert missing.returncode != 0 and "system_prompt.masked.txt" in missing.stderr
    assert not record.exists()
    for folder, prompt in [
        (dataset.parent, "default prompt"),
        (custom.parent, "custom prompt"),
    ]:
        (folder / "prompts").mkdir()
        (folder / "prompts/system_prompt.masked.txt").write_text(prompt + "\n")
    result = run(ADAPTER_PATH="sft/checkpoint-10")
    assert result.returncode == 0, result.stderr
    args, solution = json.loads(record.read_text())
    for option in ("--adapters", "--ref_adapters"):
        assert args[args.index(option) + 1] == "sft/checkpoint-10"
    assert (
        json.loads((tmp_path / "effective.json").read_text())["prompt"]
        == "default prompt"
    )
    assert not Path(args[args.index("--system") + 1]).exists()
    assert solution == {"a": 1}
    assert "solution" not in json.loads(dataset.read_text())
    assert not Path(args[args.index("--config") + 1]).exists()

    state = tmp_path / "effective.json"
    result = run(
        "--max_steps",
        "1",
        "--learning-rate=0.001",
        "--output_dir",
        "outputs/smoke",
        "--model=cli/model",
        MODEL_PATH="env/model",
        ARTIFACT_DIR="artifacts",
        CUDA_VISIBLE_DEVICES="4,7",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(state.read_text()) == {
        "model": "cli/model",
        "prompt": "default prompt",
        "output_dir": "outputs/smoke",
        "learning_rate": "0.001",
        "max_steps": "1",
        "num_train_epochs": None,
        "workers": "2",
    }
    assert (tmp_path / "artifacts/smoke/v1-run").is_dir()
    assert run(CUDA_VISIBLE_DEVICES="4", NPROC_PER_NODE="2").returncode != 0
    assert run(CUDA_VISIBLE_DEVICES="").returncode != 0
    assert run(CUDA_VISIBLE_DEVICES="3,3").returncode != 0

    for option in (["--dataset", "custom.jsonl"], ["--dataset=custom.jsonl"]):
        result = run(*option)
        assert result.returncode == 0, result.stderr
        args, solution = json.loads(record.read_text())
        assert "--adapters" not in args and "--ref_adapters" not in args
        assert json.loads(state.read_text())["prompt"] == "custom prompt"
        assert solution == {"a": 2}
        assert "solution" not in json.loads(custom.read_text())

    custom.write_text(
        json.dumps(dict(json.loads(custom.read_text()), solution='{"a":99}'))
    )
    result = run("--dataset=custom.jsonl")
    assert result.returncode != 0 and "conflicting solution" in result.stderr

    config = "configs/sft/qwen3_5_4b.yaml"
    (tmp_path / config).parent.mkdir()
    shutil.copy(root / config, tmp_path / config)
    original = (tmp_path / config).read_bytes()
    assert run("--dataset", custom.name).returncode != 0  # conflicting solution
    custom.write_text(json.dumps({"input": "html", "output": ["red", "green"]}))
    original_data = custom.read_bytes()
    for option in (["--dataset", custom.name], ["--dataset=" + custom.name]):
        result = run(*option, skip_download=False)
        assert result.returncode == 0, result.stderr
        args, selected = json.loads(record.read_text())
        assert json.loads(state.read_text())["prompt"] == "custom prompt"
        assert selected == ["red", "green"]
        assert custom.read_bytes() == original_data
        assert not Path(args[args.index("--config") + 1]).exists()
        assert (tmp_path / config).read_bytes() == original
    assert run("--dataset=missing.jsonl").returncode != 0
    assert run("--dataset", "--max_steps", "1").returncode != 0
    assert run("--dataset", custom.name, "--dataset=" + custom.name).returncode != 0
    result = run("--num_train_epochs=1", CUDA_VISIBLE_DEVICES="3")
    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text())[1] == {"a": 1}
    assert json.loads(state.read_text())["num_train_epochs"] == "1"
    assert json.loads(state.read_text())["workers"] == "1"
