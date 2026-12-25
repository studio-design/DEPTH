"""Unit tests for depth.responses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


from depth.responses import (  # noqa: E402
    extract_after_think,
    load_generations,
    strip_code_block,
)


class TestExtractAfterThink:
    def test_returns_text_after_last_close_tag_with_flag(self):
        assert extract_after_think("<think>r</think>{}") == ("{}", True)

    def test_uses_last_close_tag(self):
        text, present = extract_after_think("<think>a</think>x</think>y")
        assert text == "y"
        assert present is True

    def test_no_tag_returns_original_and_false(self):
        assert extract_after_think("{}") == ("{}", False)

    def test_empty_after_close_tag(self):
        assert extract_after_think("<think>x</think>") == ("", True)


class TestStripCodeBlock:
    def test_removes_json_fence(self):
        assert strip_code_block('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_no_fence_returns_unchanged(self):
        assert strip_code_block('{"a": 1}') == '{"a": 1}'

    def test_removes_bare_fence(self):
        assert strip_code_block('```\n{"a": 1}\n```') == '{"a": 1}'

    def test_fence_opener_without_newline_returns_stripped(self):
        assert strip_code_block("```") == "```"


class TestLoadGenerations:
    def _write(self, tmp_path: Path, rows: list[dict]) -> Path:
        path = tmp_path / "generations.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return path

    def test_strips_think_prefix_from_response(self, tmp_path: Path):
        path = self._write(
            tmp_path, [{"response": "<think>r</think>{}", "labels": "{}"}]
        )
        preds, golds = self._load(path)
        assert preds == ["{}"]
        assert golds == ["{}"]

    def test_invalid_row_stops_evaluation(self, tmp_path: Path):
        path = tmp_path / "g.jsonl"
        path.write_text('\n{bad}\n{"response": "{}"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSONL row"):
            load_generations(path)

    @pytest.mark.parametrize("missing", [0, 1, 2])
    def test_partial_labels_do_not_shift_rows(self, tmp_path, missing):
        rows = [{"response": str(i), "labels": str(i)} for i in range(3)]
        del rows[missing]["labels"]
        with pytest.raises(ValueError, match="2/3"):
            self._load(self._write(tmp_path, rows))

    @pytest.mark.parametrize("field", ["labels", "response"])
    def test_null_fields_are_rejected(self, tmp_path, field):
        row = {"response": "{}", "labels": "{}", field: None}
        with pytest.raises(ValueError, match=field):
            self._load(self._write(tmp_path, [row]))

    def test_strip_code_block_flag(self, tmp_path: Path):
        path = self._write(
            tmp_path, [{"response": '```json\n{"a": 1}\n```', "labels": "{}"}]
        )
        preds, _ = load_generations(
            path, ground_truth_key="labels", do_strip_code_block=True
        )
        assert preds == ['{"a": 1}']

    def test_non_string_response_is_json_serialized(self, tmp_path: Path):
        path = self._write(tmp_path, [{"response": {"a": 1}, "labels": "{}"}])
        preds, _ = self._load(path)
        assert preds == ['{"a": 1}']

    def test_missing_ground_truth_key_is_skipped(self, tmp_path: Path):
        path = self._write(tmp_path, [{"response": "{}"}])
        preds, golds = self._load(path)
        assert preds == ["{}"]
        assert golds == []

    def test_non_string_ground_truth_is_json_serialized(self, tmp_path: Path):
        path = self._write(tmp_path, [{"response": "{}", "labels": {"a": 1}}])
        _, golds = self._load(path)
        assert golds == ['{"a": 1}']

    def _load(self, path: Path):
        return load_generations(path, ground_truth_key="labels")
