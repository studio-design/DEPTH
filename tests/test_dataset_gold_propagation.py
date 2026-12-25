"""Track the reference JSON through dataset conversion and evaluation.

Training rows carry the target as both the assistant message and the GRPO
solution. Evaluation reads the target from the labels field. These tests
use synthetic rows and do not launch ms-swift.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from depth.inference.xgrammar_sglang import load_dataset
from depth.data.download import (
    convert_to_messages_format,
    download_from_hf,
    prepare_grpo_split,
    run_download,
)
from depth.metrics.nest_bench import Evaluator, evaluate_io_from_path
from depth.responses import load_generations

# The HTML contains the title and breakpoint but omits the fill color.
_INPUT_HTML = (
    "<!DOCTYPE html><html><body><h1>Welcome</h1><p class='w'>1280</p></body></html>"
)
_OUTPUT_OBJ = {
    "breakPoints": [1280],
    "pages": [
        {
            "view": {
                "content": {"type": "box", "fill": "#ff0000"},
                "children": [
                    {"content": {"type": "text", "characters": "Welcome"}},
                    {"content": {"type": "box"}},
                ],
            }
        }
    ],
}
_OUTPUT_JSON = json.dumps(_OUTPUT_OBJ, ensure_ascii=False)


def _write_generations(path: Path, response: str) -> None:
    """Write one row in the shape xgrammar / swift infer produces (response / labels=output / messages)."""
    row = {
        "response": response,
        "labels": _OUTPUT_JSON,
        "messages": [{"role": "user", "content": _INPUT_HTML}],
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


class TestConvertPreservesGold:
    def test_output_becomes_assistant_message(self, tmp_path: Path):
        src = tmp_path / "train.jsonl"
        src.write_text(
            json.dumps({"input": _INPUT_HTML, "output": _OUTPUT_JSON}) + "\n",
            encoding="utf-8",
        )
        out = convert_to_messages_format(src, tmp_path / "train.messages.jsonl")
        rows = [json.loads(line) for line in out.read_text().splitlines() if line]
        assert len(rows) == 1
        msgs = rows[0]["messages"]
        assert msgs[0] == {"role": "user", "content": _INPUT_HTML}
        assert msgs[1] == {"role": "assistant", "content": _OUTPUT_JSON}
        assert rows[0]["solution"] == _OUTPUT_JSON

    def test_existing_training_messages_keep_one_solution_on_reconversion(
        self, tmp_path: Path
    ):
        already = {
            "messages": [
                {"role": "user", "content": _INPUT_HTML},
                {"role": "assistant", "content": _OUTPUT_JSON},
            ]
        }
        src = tmp_path / "train.jsonl"
        src.write_text(json.dumps(already) + "\n", encoding="utf-8")
        out = convert_to_messages_format(src, tmp_path / "train.messages.jsonl")
        before = out.read_bytes()
        convert_to_messages_format(out, include_solution=True)
        assert out.read_bytes() == before
        rows = [json.loads(line) for line in out.read_text().splitlines() if line]
        assert rows == [dict(already, solution=_OUTPUT_JSON)]
        assert prepare_grpo_split(out, tmp_path / "unused.jsonl") == out

    @pytest.mark.parametrize("existing", ['{"v":true}', None, "invalid", '{"v":"1"}'])
    def test_conflicting_solution_is_rejected(self, tmp_path, existing):
        path = tmp_path / "train.jsonl"
        before = json.dumps({"input": "x", "output": {"v": 1}, "solution": existing})
        path.write_text(before)
        with pytest.raises(ValueError):
            convert_to_messages_format(path)
        assert path.read_text() == before

    def test_reject_target_that_would_remain_in_the_prompt(self, tmp_path):
        path = tmp_path / "train.jsonl"
        path.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "assistant", "content": "{}"},
                        {"role": "user", "content": "x"},
                    ]
                }
            )
        )
        with pytest.raises(ValueError, match="final assistant"):
            convert_to_messages_format(path)

    @pytest.mark.parametrize(
        "bad",
        [
            "{not json",
            '{"foo":1}',
            '{"messages":[]}',
            '{"input":"x","output":null}',
            '{"input":"x","output":"invalid"}',
            '{"input":"x","output":"null"}',
            '{"input":"x","output":{"value": NaN}}',
            '{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"invalid"}]}',
        ],
    )
    def test_bad_row_preserves_original_file(self, tmp_path, bad):
        path = tmp_path / "train.jsonl"
        good = json.dumps({"input": _INPUT_HTML, "output": _OUTPUT_JSON})
        original = f"{good}\n{bad}\n"
        path.write_text(original)
        with pytest.raises(ValueError, match="train.jsonl:2"):
            convert_to_messages_format(path)
        assert path.read_text() == original
        assert list(tmp_path.iterdir()) == [path]

    def test_xgrammar_reads_same_pair_before_and_after_conversion(self, tmp_path):
        path = tmp_path / "test.jsonl"
        pair = {"input": _INPUT_HTML, "output": _OUTPUT_JSON}
        path.write_text(json.dumps(pair))
        assert load_dataset(path) == [pair]
        convert_to_messages_format(path)
        assert load_dataset(path) == [pair]


class TestMetricsUseOutputAsGold:
    def test_perfect_prediction_scores_one(self, tmp_path: Path):
        gen = tmp_path / "generations.jsonl"
        _write_generations(gen, response=_OUTPUT_JSON)

        preds, golds = load_generations(gen, ground_truth_key="labels")
        assert golds == [_OUTPUT_JSON]

        scores = Evaluator().evaluate(preds, golds)
        assert scores["PR"] == 1.0
        assert scores["TSF"] == 1.0
        assert scores["KVF"] == 1.0

        io_result = evaluate_io_from_path(gen)
        assert io_result is not None
        io_metrics, _ = io_result
        assert io_metrics["F1_in"] == 1.0
        assert io_metrics["F1_out"] == 1.0

    def test_mismatch_is_scored_against_gold(self, tmp_path: Path):
        # Changing only the fill color lowers KVF while preserving the path set.
        wrong = json.loads(_OUTPUT_JSON)
        wrong["pages"][0]["view"]["content"]["fill"] = "#00ff00"
        gen = tmp_path / "generations.jsonl"
        _write_generations(gen, response=json.dumps(wrong, ensure_ascii=False))

        preds, golds = load_generations(gen, ground_truth_key="labels")
        scores = Evaluator().evaluate(preds, golds)
        assert scores["PR"] == 1.0
        assert scores["TSF"] == 1.0
        kvf = scores["KVF"]
        assert kvf is not None and 0.0 < kvf < 1.0


class TestDownloadCli:
    PROMPT = "prompts/system_prompt.masked.txt"
    DOCUMENTS = {"LICENSE.md": "agreement", "THIRD_PARTY_NOTICES.md": "notices"}

    @staticmethod
    def _download(files):
        def fetch(*, filename, local_dir, **kwargs):
            path = Path(local_dir) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            data = files[filename]
            if isinstance(data, Exception):
                raise data
            path.write_text(data)
            return str(path)

        return fetch

    @pytest.mark.parametrize("failure", ["missing", "short", "shards"])
    def test_full_release_requires_both_complete_splits(self, tmp_path, failure):
        pair = json.dumps({"input": "x", "output": "{}"}) + "\n"
        files = {
            "missing": {"train.jsonl": pair * 5006},
            "short": {"train.jsonl": pair * 5006, "test.jsonl": pair},
            "shards": {"train01.jsonl": pair},
        }[failure]
        files[self.PROMPT] = "two shots"
        test = tmp_path / "test.jsonl"
        test.write_text("older data")
        with (
            patch("depth.data.download.HfApi") as hub,
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ),
        ):
            hub.return_value.list_repo_files.return_value = list(files)
            with pytest.raises(ValueError, match="expected 1251|Missing downloaded"):
                download_from_hf("StudioDesign/NEST-Bench", tmp_path, convert=True)
        assert test.read_text() == "older data"
        assert list(tmp_path.iterdir()) == [test]

    @pytest.mark.parametrize("convert", [False, True])
    @pytest.mark.parametrize(
        "name,count", [("test.jsonl", 1251), ("train.jsonl", 5006)]
    )
    def test_selected_release_split_still_checks_count(
        self, tmp_path, convert, name, count
    ):
        pair = json.dumps({"input": "x", "output": "{}"}) + "\n"
        args = argparse.Namespace(
            repo="StudioDesign/NEST-Bench",
            output=tmp_path,
            files=[name],
            revision="main",
            convert=convert,
        )
        files = {name: pair, self.PROMPT: "two shots", **self.DOCUMENTS}
        with (
            patch("depth.data.download.HfApi") as hub,
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ) as fetch,
        ):
            hub.return_value.dataset_info.return_value.sha = "a" * 40
            with pytest.raises(ValueError, match=f"expected {count} sections, got 1"):
                run_download(args)
            assert not (tmp_path / name).exists()
            assert not (tmp_path / self.PROMPT).exists()
            files[name] = pair * count
            fetch.reset_mock()
            assert run_download(args) == 0
        assert [
            (c.kwargs["filename"], c.kwargs["revision"]) for c in fetch.call_args_list
        ] == [
            (name, "a" * 40),
            (self.PROMPT, "a" * 40),
            ("LICENSE.md", "a" * 40),
            ("THIRD_PARTY_NOTICES.md", "a" * 40),
        ]
        for doc, contents in self.DOCUMENTS.items():
            assert (tmp_path / doc).read_text() == contents
        assert (tmp_path / self.PROMPT).read_text() == "two shots"
        rows = (tmp_path / name).read_text().splitlines()
        assert len(rows) == count
        assert ("messages" in json.loads(rows[0])) == convert

    @pytest.mark.parametrize(
        "repo,selected",
        [
            ("StudioDesign/NEST-Bench", ["test.jsonl", PROMPT, *DOCUMENTS]),
            ("StudioDesign/NEST-Bench", ["README.md"]),
            ("other/dataset", ["test.jsonl"]),
        ],
    )
    def test_no_duplicate_or_unrelated_downloads(self, tmp_path, repo, selected):
        pair = json.dumps({"input": "x", "output": "{}"}) + "\n"
        files = {
            "test.jsonl": pair * 1251,
            self.PROMPT: "two shots",
            **self.DOCUMENTS,
            "README.md": "card",
        }
        with (
            patch("depth.data.download.HfApi"),
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ) as fetch,
        ):
            download_from_hf(repo, tmp_path, files=selected)
        assert [c.kwargs["filename"] for c in fetch.call_args_list] == selected

    def test_release_download_pins_prompt_and_splits(self, tmp_path):
        pair = json.dumps({"input": "x", "output": "{}"}) + "\n"
        files = {
            "train.jsonl": pair * 5006,
            "test.jsonl": pair * 1251,
            self.PROMPT: "two shots\n",
            **self.DOCUMENTS,
        }
        repo = "StudioDesign/NEST-Bench"
        commit = "b" * 40
        with (
            patch("depth.data.download.HfApi") as hub,
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ) as fetch,
        ):
            hub.return_value.dataset_info.return_value.sha = commit
            hub.return_value.list_repo_files.return_value = list(files)
            paths = download_from_hf(repo, tmp_path, revision="v1", convert=True)
        hub.return_value.dataset_info.assert_called_once_with(repo, revision="v1")
        hub.return_value.list_repo_files.assert_called_once_with(
            repo, repo_type="dataset", revision=commit
        )
        assert paths == [tmp_path / name for name in files]
        assert [c.kwargs["revision"] for c in fetch.call_args_list] == [commit] * len(
            files
        )
        assert (tmp_path / self.PROMPT).read_text() == "two shots\n"

    def test_partial_update_keeps_other_split_with_its_prompt(self, tmp_path):
        (tmp_path / "train.jsonl").write_text("existing train")
        prompt = tmp_path / self.PROMPT
        prompt.parent.mkdir()
        prompt.write_text("existing prompt")
        files = {"test.jsonl": "new test", self.PROMPT: "new prompt", **self.DOCUMENTS}
        with (
            patch("depth.data.download.HfApi"),
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ),
            pytest.raises(ValueError, match="Prompt mismatch"),
        ):
            download_from_hf("StudioDesign/NEST-Bench", tmp_path, files=["test.jsonl"])
        assert prompt.read_text() == "existing prompt"
        assert not (tmp_path / "test.jsonl").exists()

    def test_prompt_failure_does_not_replace_split(self, tmp_path):
        test = tmp_path / "test.jsonl"
        test.write_text("old test")
        files = {
            "test.jsonl": "new test",
            self.PROMPT: FileNotFoundError("prompt missing"),
        }
        with (
            patch("depth.data.download.HfApi"),
            patch(
                "depth.data.download.hf_hub_download", side_effect=self._download(files)
            ),
            pytest.raises(FileNotFoundError, match="prompt missing"),
        ):
            download_from_hf("StudioDesign/NEST-Bench", tmp_path, files=[test.name])
        assert test.read_text() == "old test"

    @pytest.mark.parametrize("failure", ["network", "conversion", "install"])
    def test_failed_download_preserves_all_files(self, tmp_path, monkeypatch, failure):
        pair = json.dumps({"input": "new", "output": "{}"}) + "\n"
        train, test = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
        train.write_text('{"solution":"old"}')
        test.write_text("old test")
        files: dict[str, str | OSError] = {
            "extra/notes.txt": "new",
            train.name: pair,
            test.name: pair,
        }
        if failure == "network":
            files[test.name] = OSError("offline")
        elif failure == "conversion":
            files[test.name] = "invalid JSON"
        else:
            replace = Path.replace

            def fail_second_split(src, dst):
                if dst == test and src.parent.name == "incoming":
                    raise OSError("cannot install test")
                return replace(src, dst)

            monkeypatch.setattr(Path, "replace", fail_second_split)
        with patch(
            "depth.data.download.hf_hub_download", side_effect=self._download(files)
        ):
            with pytest.raises(
                (OSError, ValueError), match="offline|invalid JSON|cannot install"
            ):
                download_from_hf(
                    "example/data", tmp_path, files=list(files), convert=True
                )
        assert train.read_text() == '{"solution":"old"}'
        assert test.read_text() == "old test"
        assert not (tmp_path / "extra/notes.txt").exists()

    def test_only_downloaded_files_are_converted(self, tmp_path):
        train, test = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
        pair = json.dumps({"input": _INPUT_HTML, "output": _OUTPUT_JSON})
        test.write_text("a different test split")
        files = {train.name: pair, "nested/notes.txt": "notes"}
        with patch(
            "depth.data.download.hf_hub_download", side_effect=self._download(files)
        ):
            paths = download_from_hf(
                "example/repo", tmp_path, files=list(files), convert=True
            )
        assert paths == [train, tmp_path / "nested/notes.txt"]
        assert paths[1].read_text() == "notes"
        assert json.loads(train.read_text())["solution"] == _OUTPUT_JSON
        assert test.read_text() == "a different test split"

    def test_convert_includes_test_split(self, tmp_path):
        test = tmp_path / "test.jsonl"
        files = {test.name: json.dumps({"input": _INPUT_HTML, "output": _OUTPUT_JSON})}
        with patch(
            "depth.data.download.hf_hub_download", side_effect=self._download(files)
        ):
            download_from_hf("example/repo", tmp_path, files=[test.name], convert=True)
        row = json.loads(test.read_text())
        assert row["messages"][1]["content"] == _OUTPUT_JSON
        assert "solution" not in row

    def test_missing_repo_returns_1(self, tmp_path: Path):
        args = argparse.Namespace(
            repo=None,
            output=tmp_path,
            files=None,
            revision="main",
            convert=False,
        )
        with patch("depth.data.download.download_from_hf") as mock_dl:
            assert run_download(args) == 1
        mock_dl.assert_not_called()

    def test_dotfiles_excluded_when_files_none(self, tmp_path: Path):
        repo_files = [".gitattributes", "README.md", "train.jsonl", ".hidden"]
        fake_api = MagicMock()
        fake_api.list_repo_files.return_value = repo_files
        with (
            patch("depth.data.download.HfApi", return_value=fake_api),
            patch("depth.data.download.hf_hub_download") as mock_hub,
        ):
            mock_hub.side_effect = self._download(dict.fromkeys(repo_files, "text"))
            download_from_hf("your-org/your-dataset", tmp_path, files=None)

        requested = [call.kwargs["filename"] for call in mock_hub.call_args_list]
        assert requested == ["README.md", "train.jsonl"]
        assert not any(f.startswith(".") for f in requested)
