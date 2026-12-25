"""Check macro-averaged NEST-Bench metrics against a fixed ten-row fixture.

The evaluator rejects the invalid reference. The remaining nine rows
include malformed and empty predictions, nested and fenced JSON, missing
and extra keys, and values absent from the HTML.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from depth.metrics.nest_bench import Evaluator, evaluate_io_from_path
from depth.responses import load_generations


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "golden_generations.jsonl"

_ABS = 5e-5  # 4-decimal tolerance


@pytest.fixture(scope="module")
def loaded() -> tuple[list[str], list[str]]:
    return load_generations(FIXTURE, "response", "labels", do_strip_code_block=True)


def test_fixture_record_count(loaded: tuple[list[str], list[str]]) -> None:
    preds, golds = loaded
    assert len(preds) == 10
    assert len(golds) == 10


def test_pr_tsf_kvf_are_pinned(loaded: tuple[list[str], list[str]]) -> None:
    preds, golds = loaded
    evaluator = Evaluator()
    assert evaluator.pass_rate(preds) == pytest.approx(0.8, abs=_ABS)
    with pytest.raises(ValueError, match="pair 10: invalid reference JSON"):
        evaluator.evaluate(preds, golds)
    # Only the first nine fixture rows have valid references. Pin all three
    # metrics on that same set, including the two invalid predictions.
    m = evaluator.evaluate(preds[:9], golds[:9])
    assert m["PR"] == pytest.approx(7 / 9, abs=_ABS)
    assert m["TSF"] == pytest.approx(0.7222, abs=_ABS)
    assert m["KVF"] == pytest.approx(0.6630, abs=_ABS)


def test_io_f1_is_pinned() -> None:
    result = evaluate_io_from_path(FIXTURE)
    assert result is not None
    metrics, _meta = result
    assert metrics["F1_in"] == pytest.approx(0.7778, abs=_ABS)
    assert metrics["F1_out"] == pytest.approx(0.6667, abs=_ABS)
    assert metrics["P_in"] == pytest.approx(0.7778, abs=_ABS)
    assert metrics["R_in"] == pytest.approx(0.7778, abs=_ABS)
    assert metrics["P_out"] == pytest.approx(0.6667, abs=_ABS)
    assert metrics["R_out"] == pytest.approx(0.6667, abs=_ABS)


def test_io_aggregation_meta_is_pinned() -> None:
    # io_samples=9 (gold-parse-fail skipped), io_parse_failed=2, io_skipped=1.
    # This accounting sets the macro-average denominator.
    result = evaluate_io_from_path(FIXTURE)
    assert result is not None
    _metrics, meta = result
    assert meta == {"io_samples": 9, "io_parse_failed": 2, "io_skipped": 1}
