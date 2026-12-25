"""Unit tests for depth.metrics.nest_bench."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from depth.metrics import nest_bench  # noqa: E402
from depth.metrics.nest_bench import (  # noqa: E402
    Evaluator,
    evaluate_io_from_path,
    main,
    print_report,
)


class TestPassRate:
    def test_parse_only_counts_valid_json(self):
        # PR is parse-only: no schema validation.
        assert Evaluator().pass_rate(['{"a": 1}', "not json", "[]"]) == 2 / 3

    def test_empty_is_zero(self):
        assert Evaluator().pass_rate([]) == 0.0


class TestEvaluate:
    def test_perfect_match(self):
        m = Evaluator().evaluate(['{"a": 1}'], ['{"a": 1}'])
        assert m == {"PR": 1.0, "TSF": 1.0, "KVF": 1.0}

    def test_parse_failure_scores_zero_for_tsf_kvf(self):
        m = Evaluator().evaluate(["bad"], ['{"a": 1}'])
        assert m["PR"] == 0.0
        assert m["TSF"] == 0.0
        assert m["KVF"] == 0.0

    def test_structure_match_value_mismatch(self):
        # Same path, different value: TSF matches, KVF does not.
        m = Evaluator().evaluate(['{"a": 1}'], ['{"a": 2}'])
        assert m["TSF"] == 1.0
        assert m["KVF"] == 0.0

    def test_one_incorrect_leaf_does_not_penalize_ancestors(self):
        pred = '{"section": [{"x": 1, "y": 0}]}'
        gold = '{"section": [{"x": 1, "y": 2}]}'
        result = Evaluator().evaluate([pred], [gold])
        assert result == {"PR": 1.0, "TSF": 1.0, "KVF": 0.5}

    def test_no_ground_truths_yields_none_tsf_kvf(self):
        m = Evaluator().evaluate(['{"a": 1}'], None)
        assert m["PR"] == 1.0
        assert m["TSF"] is None
        assert m["KVF"] is None

    def test_partial_labels_are_rejected(self):
        with pytest.raises(ValueError):
            Evaluator().evaluate(['{"a": 1}', '{"b": 2}'], ['{"a": 1}'])

    def test_bad_reference_stops_evaluation(self):
        predictions = ['{"a": 1}', "{}", '{"b": 2}']
        with pytest.raises(ValueError, match="pair 2: invalid reference"):
            Evaluator().evaluate(
                predictions, [predictions[0], "broken", predictions[2]]
            )


class TestEvaluateIo:
    def test_reports_f1_in_out_without_overall(self, tmp_path: Path):
        path = tmp_path / "generations.jsonl"
        record = {
            "response": '{"color": "#fff", "type": "root"}',
            "labels": '{"color": "#fff", "type": "root"}',
            "messages": [{"role": "user", "content": "<div>#fff</div>"}],
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        result = evaluate_io_from_path(path)
        assert result is not None
        metrics, _ = result
        assert "F1_in" in metrics
        assert "F1_out" in metrics
        assert "F1_overall" not in metrics

    def test_returns_none_without_messages(self, tmp_path: Path):
        path = tmp_path / "generations.jsonl"
        path.write_text(
            json.dumps({"response": "{}", "labels": "{}"}) + "\n", encoding="utf-8"
        )
        assert evaluate_io_from_path(path) is None


def _write_generations(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


class TestMain:
    def test_writes_metrics_json_with_meta(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        gen = tmp_path / "generations.jsonl"
        out = tmp_path / "metrics.json"
        _write_generations(
            gen,
            [
                {"response": '{"a": 1}', "labels": '{"a": 1}'},
                {"response": "not json", "labels": '{"a": 2}'},
            ],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "nest_bench",
                str(gen),
                "--output",
                str(out),
                "--allow-partial",
                "--skip-io",
            ],
        )

        assert main() == 0
        assert out.exists()

        saved = json.loads(out.read_text(encoding="utf-8"))
        # None-valued metrics (F1_* under --skip-io) are filtered from the saved JSON.
        assert "F1_in" not in saved
        assert "F1_out" not in saved
        assert saved["PR"] == 0.5
        assert saved["_meta"] == {
            "samples": 2,
            "ground_truths": 2,
            "reference_checked": False,
        }

    def test_file_not_found_returns_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        missing = tmp_path / "missing.jsonl"
        monkeypatch.setattr(
            sys, "argv", ["nest_bench", str(missing), "--allow-partial"]
        )
        assert main() == 1

    def test_no_predictions_returns_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        gen = tmp_path / "empty.jsonl"
        gen.write_text("", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["nest_bench", str(gen), "--allow-partial"])
        assert main() == 1

    def test_wandb_disabled_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        gen = tmp_path / "generations.jsonl"
        out = tmp_path / "metrics.json"
        _write_generations(gen, [{"response": '{"a": 1}', "labels": '{"a": 1}'}])
        fake_wandb = MagicMock()
        monkeypatch.setattr(nest_bench, "wandb", fake_wandb)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "nest_bench",
                str(gen),
                "--output",
                str(out),
                "--allow-partial",
                "--skip-io",
            ],
        )

        assert main() == 0
        fake_wandb.init.assert_not_called()
        fake_wandb.log.assert_not_called()


class TestPrintReport:
    def test_none_metrics_render_as_na(self, capsys: pytest.CaptureFixture[str]):
        print_report({"PR": 1.0, "TSF": None, "KVF": None}, samples=3)
        out = capsys.readouterr().out
        assert "N/A" in out
        assert "Samples: 3" in out


@pytest.mark.parametrize("custom", ["response", "labels", "both"])
def test_cli_uses_selected_columns_for_all_five_metrics(tmp_path, monkeypatch, custom):
    gold = '{"text":"Welcome","component":"Header"}'
    row = {
        "messages": [{"role": "user", "content": "<h1>Welcome</h1>"}],
        "response": gold,
        "labels": gold,
    }
    src = tmp_path / "run.jsonl"
    argv = ["nest_bench", str(src), "--allow-partial"]
    for key, flag in [("response", "--response-key"), ("labels", "--ground-truth-key")]:
        if custom in (key, "both"):
            row[key] = "{}" if key == "response" else '{"wrong":false}'
            row["new_" + key] = gold
            argv.extend([flag, "new_" + key])
    src.write_text(json.dumps(row))
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    scores = json.loads(src.with_suffix(".metrics.json").read_text())
    for metric in ("PR", "TSF", "KVF", "F1_in", "F1_out"):
        assert scores[metric] == 1.0


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "partial",
        "repeat",
        "wrong_html",
        "wrong_type",
        "invalid",
        "unlabeled",
        "extra",
    ],
)
def test_match_test_pairs_before_writing_metrics(tmp_path, monkeypatch, case):
    split = tmp_path / "test.jsonl"
    run = tmp_path / "generations.jsonl"
    # Repeated HTML is intentional. Reordering rows or object keys is harmless.
    _write_generations(
        split,
        [
            {"input": "same", "output": {"a": 1, "b": 2}},
            {"input": "same", "output": {"a": 2}},
            {"input": "other", "output": {"a": 3}},
        ],
    )
    rows: list[dict] = [
        {"messages": [{"role": "user", "content": html}], "labels": y, "response": y}
        for html, y in [
            ("other", {"a": 3}),
            ("same", {"a": 2}),
            ("same", '{"b":2,"a":1}'),
        ]
    ]
    if case == "partial":
        rows.pop()
    elif case == "repeat":
        rows[1] = rows[0]
    elif case == "wrong_html":
        rows[0]["messages"][0]["content"] = "same"
    elif case == "wrong_type":
        rows[-1]["labels"] = {"b": 2, "a": True}
    elif case == "invalid":
        rows[1]["labels"] = "{"
    elif case == "unlabeled":
        for row in rows:
            del row["labels"]
    elif case == "extra":
        rows.append(rows[0])
    _write_generations(run, rows)
    monkeypatch.setattr(
        sys, "argv", ["nest_bench", str(run), "--reference", str(split)]
    )
    output = run.with_suffix(".metrics.json")
    if case == "valid":
        assert main() == 0
        assert json.loads(output.read_text())["KVF"] == 1
    else:
        assert main() == 1
        assert not output.exists()


def test_eval_script_isolates_outputs_and_rejects_reuse(tmp_path):
    """Emulate swift's append mode. No model, network or GPU is needed."""
    import os
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("eval.sh", "setup_env.sh"):
        shutil.copy(root / "scripts" / name, scripts / name)
    # A config without a tokenizer skips the optional throughput step.
    (tmp_path / "test.yaml").write_text("val_dataset: test.jsonl")
    _write_generations(
        tmp_path / "test.jsonl", [{"input": "<p>1</p>", "output": {"v": 1}}]
    )
    swift = tmp_path / "swift"
    swift.write_text("""#!/usr/bin/env python
import json, sys
from pathlib import Path
prompt = Path(sys.argv[sys.argv.index("--system")+1])
assert prompt.suffix == ".txt" and prompt.parent.stat().st_mode & 0o077 == 0
assert prompt.read_text() == "evaluation prompt" and "evaluation prompt" not in sys.argv
response = '{"v":1}' if '--adapters' in sys.argv else '{"v":2}'
with open(sys.argv[sys.argv.index("--result_path")+1], "a") as out:
    print(json.dumps({"messages":[{"role":"user","content":"<p>1</p>"}],"labels":'{"v":1}', "response":response}), file=out)
""")
    swift.chmod(0o755)

    def run(target, *args):
        return subprocess.run(
            ["bash", "scripts/eval.sh", "--skip-download", *args, "test.yaml"],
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
                "ARTIFACT_DIR": target,
                "CUDA_VISIBLE_DEVICES": "1,4",
                "TMPDIR": str(tmp_path),
            },
            capture_output=True,
            text=True,
        )

    for adapter in ("", " "):
        result = run("depth", adapter)
        assert result.returncode != 0 and "empty adapter" in result.stderr
        assert not (tmp_path / "depth").exists()

    missing = run("missing-prompt")
    assert missing.returncode != 0 and "system_prompt.masked.txt" in missing.stderr
    assert not (tmp_path / "missing-prompt/generations.jsonl").exists()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/system_prompt.masked.txt").write_text("evaluation prompt\n")

    for target, args, kvf in (("depth", ["./scripts"], 1.0), ("base", [], 0.0)):
        result = run(target, *args)
        assert result.returncode == 0, result.stderr
        assert not list(tmp_path.glob("depth-eval.*"))
        metrics = json.loads(
            (tmp_path / target / "generations.metrics.json").read_text()
        )
        assert metrics["_meta"]["samples"] == 1
        assert metrics["KVF"] == kvf
    output = tmp_path / "depth" / "generations.jsonl"
    before = output.read_bytes()
    retry = run("depth")
    assert retry.returncode != 0 and "ARTIFACT_DIR" in retry.stderr
    assert output.read_bytes() == before

    _write_generations(
        tmp_path / "test.jsonl",
        [
            {"input": "<p>1</p>", "output": {"v": 1}},
            {"input": "<p>2</p>", "output": {"v": 2}},
        ],
    )
    partial = run("partial")
    assert partial.returncode != 0 and "missing 1 reference pair" in partial.stderr
    assert not (tmp_path / "partial/generations.metrics.json").exists()

    monitor = tmp_path / "nvidia-smi"
    monitor.write_text(
        '#!/bin/sh\necho "$@" > monitor.args\necho $$ > monitor.pid\nexec sleep 15\n'
    )
    monitor.chmod(0o755)
    swift.write_text("""#!/usr/bin/env python
import time
from pathlib import Path
for _ in range(200):
    if Path("monitor.pid").exists():
        raise SystemExit(17)
    time.sleep(0.01)
raise SystemExit(18)
""")
    failed = run("failed")
    assert failed.returncode == 17
    assert "--id=1,4" in (tmp_path / "monitor.args").read_text().split()
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "monitor.pid").read_text()), 0)
    assert not list(tmp_path.glob("gpu-mem.*"))


def test_reference_limit_checks_the_entire_prediction_file(tmp_path, monkeypatch):
    split = tmp_path / "test.jsonl"
    run = tmp_path / "generations.jsonl"
    _write_generations(split, [{"input": "x", "output": {"n": i}} for i in range(3)])
    rows = [
        {
            "messages": [{"role": "user", "content": "x"}],
            "labels": {"n": i},
            "response": "{}",
        }
        for i in range(3)
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        ["nest_bench", str(run), "--reference", str(split), "--reference-limit", "2"],
    )
    for invalid in (rows, rows[:1], rows[1:]):
        _write_generations(run, invalid)
        assert main() == 1
        assert not run.with_suffix(".metrics.json").exists()
    _write_generations(run, rows[1::-1])
    assert main() == 0
