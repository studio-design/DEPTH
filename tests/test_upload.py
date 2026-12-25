"""Unit tests for depth.data.upload."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from depth.data import upload  # noqa: E402
from depth.data.upload import (  # noqa: E402
    fix_readme_metadata,
    upload_checkpoints_to_hub,
)


class TestFixReadmeMetadata:
    def test_rewrites_base_model_line_and_strips_tag_entry(
        self, tmp_path: Path
    ) -> None:
        # PEFT emits a cache path in base_model and a "- base_model:" tag entry; both normalized, genuine tags kept.
        readme_path = tmp_path / "README.md"
        readme_path.write_text(
            "---\n"
            "base_model: /local/cache/path/snapshots/abc\n"
            "tags:\n"
            "- base_model: /local/cache/path/snapshots/abc\n"
            "- peft\n"
            "---\n"
            "# Model card\n",
            encoding="utf-8",
        )

        fix_readme_metadata(readme_path, "Qwen/Qwen3.5-4B")

        result = readme_path.read_text(encoding="utf-8")
        assert "base_model: Qwen/Qwen3.5-4B" in result
        assert "/local/cache/path/snapshots/abc" not in result
        assert "- base_model:" not in result
        assert "- peft" in result

    def test_missing_file_is_noop(self, tmp_path: Path) -> None:
        fix_readme_metadata(tmp_path / "absent.md", "Qwen/Qwen3.5-4B")
        assert not (tmp_path / "absent.md").exists()


class TestUploadCheckpoints:
    @pytest.mark.parametrize("run", [None, "v9", "v10-20260101"])
    def test_missing_checkpoint_fails_before_contacting_hub(
        self, tmp_path, monkeypatch, run
    ):
        api = MagicMock()
        monkeypatch.setattr(upload, "HfApi", api)
        if run:
            (tmp_path / run).mkdir()
            (tmp_path / run / "checkpoint-1").touch()
        with pytest.raises(ValueError):
            upload_checkpoints_to_hub(tmp_path, "org/depth", "base")
        api.assert_not_called()

    def test_select_run_requires_one_new_version(self, tmp_path):
        old = tmp_path / "v9-old"
        old.mkdir()
        previous = {old}
        with pytest.raises(ValueError, match="found 0"):
            upload.select_run(tmp_path, previous)
        new = tmp_path / "v10-new"
        new.mkdir()
        assert upload.select_run(tmp_path, previous) == new
        (tmp_path / "v10-another").mkdir()
        with pytest.raises(ValueError, match="found 2"):
            upload.select_run(tmp_path, previous)
        with pytest.raises(ValueError, match="--run-dir"):
            upload.select_run(tmp_path)

    @staticmethod
    def _adapter(checkpoint: Path):
        checkpoint.mkdir(parents=True)
        config = {"peft_type": "LORA", "base_model_name_or_path": "/local/cache"}
        (checkpoint / "adapter_config.json").write_text(json.dumps(config))
        (checkpoint / "adapter_model.bin").write_text(str(checkpoint))
        (checkpoint / "README.md").write_text("base_model: /local/cache\n")
        (checkpoint / "trainer_state.json").write_text("training metadata")

    @staticmethod
    def _hub(monkeypatch, destination):
        api = MagicMock()

        def publish(*, folder_path, path_in_repo, delete_patterns, **kwargs):
            target = destination / path_in_repo
            for name in delete_patterns:
                (target / name).unlink(missing_ok=True)
            shutil.copytree(folder_path, target, dirs_exist_ok=True)

        api.upload_folder.side_effect = publish
        monkeypatch.setattr(upload, "HfApi", MagicMock(return_value=api))
        return api

    @pytest.mark.parametrize(
        "failure",
        ["missing_config", "bad_config", "wrong_type", "missing", "empty", "ambiguous"],
    )
    def test_invalid_latest_checkpoint_fails_before_contacting_hub(
        self, tmp_path, monkeypatch, failure
    ):
        api = MagicMock()
        monkeypatch.setattr(upload, "HfApi", api)
        self._adapter(tmp_path / "v1/checkpoint-10")
        latest = tmp_path / "v1/checkpoint-20"
        self._adapter(latest)
        config, weights = latest / "adapter_config.json", latest / "adapter_model.bin"
        if failure == "missing_config":
            config.unlink()
        elif failure == "bad_config":
            config.write_text("invalid JSON")
        elif failure == "wrong_type":
            config.write_text("{}")
        elif failure == "missing":
            weights.unlink()
        elif failure == "empty":
            weights.write_bytes(b"")
        else:
            (latest / "adapter_model.safetensors").write_bytes(b"extra")
        with pytest.raises((ValueError, OSError)):
            upload_checkpoints_to_hub(tmp_path, "org/depth", "base")
        api.assert_not_called()

    def test_explicit_run_and_step_never_upload_a_sibling(self, tmp_path, monkeypatch):
        root = tmp_path / "hub"
        api = self._hub(monkeypatch, root)
        for v in ("v9", "v10"):
            for step in (100, 20):
                self._adapter(tmp_path / v / f"checkpoint-{step}")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "upload",
                "--run-dir",
                str(tmp_path / "v9"),
                "--step",
                "20",
                "--include-readme",
                "--hub-model-id",
                "org/depth",
                "--base-model",
                "base",
            ],
        )
        assert upload.main() == 0
        api.upload_folder.assert_called_once()
        checkpoint = tmp_path / "v9/checkpoint-20"
        assert (root / "adapter_model.bin").read_text() == str(checkpoint)
        assert (root / "README.md").read_text() == "base_model: base\n"
        assert (checkpoint / "README.md").read_text() == "base_model: /local/cache\n"

    def test_uploads_only_latest_adapter_at_root(self, tmp_path, monkeypatch):
        for version in ("v9-2020", "v10-2021", "v2-2022", "wandb"):
            for step in (100, 20):
                self._adapter(tmp_path / version / f"checkpoint-{step}")
        root = tmp_path / "hub"
        root.mkdir()
        (root / "adapter_model.safetensors").write_bytes(b"older weights")
        (root / "README.md").write_text("existing model card")
        api = self._hub(monkeypatch, root)
        upload_checkpoints_to_hub(tmp_path, "org/depth", "Qwen/Qwen3.5-4B")
        api.upload_folder.assert_called_once()
        kwargs = api.upload_folder.call_args.kwargs
        assert kwargs["repo_id"] == "org/depth"
        assert kwargs["delete_patterns"] == ["adapter_model.safetensors"]
        assert {p.name for p in root.iterdir()} == {
            "adapter_model.bin",
            "adapter_config.json",
            "README.md",
        }
        checkpoint = tmp_path / "v10-2021/checkpoint-100"
        assert (root / "adapter_model.bin").read_text() == str(checkpoint)
        assert (root / "README.md").read_text() == "existing model card"
        config = json.loads((root / "adapter_config.json").read_text())
        assert config["base_model_name_or_path"] == "Qwen/Qwen3.5-4B"
        assert "/local/cache" in (checkpoint / "adapter_config.json").read_text()

    def test_checkpoint_base_model_cannot_be_relabelled(self, tmp_path, monkeypatch):
        checkpoint = tmp_path / "v1/checkpoint-1"
        self._adapter(checkpoint)
        (checkpoint / "adapter_config.json").write_text(
            json.dumps(
                {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-2B"}
            )
        )
        api = self._hub(monkeypatch, tmp_path / "hub")
        with pytest.raises(ValueError, match="Qwen3.5-2B"):
            upload_checkpoints_to_hub(tmp_path, "org/depth", "Qwen/Qwen3.5-4B")
        api.upload_folder.assert_not_called()

    def test_peft_loads_uploaded_adapter_from_root(self, tmp_path, monkeypatch):
        from peft import LoraConfig, PeftModel, get_peft_model
        from torch import nn

        root = tmp_path / "hub"
        api = self._hub(monkeypatch, root)
        adapter = get_peft_model(
            nn.Sequential(nn.Linear(3, 2)), LoraConfig(target_modules=["0"], r=1)
        )
        adapter.save_pretrained(tmp_path / "v1/checkpoint-3")
        upload_checkpoints_to_hub(tmp_path, "org/depth", "org/base")
        assert api.upload_folder.call_args.kwargs["delete_patterns"] == [
            "adapter_model.bin"
        ]
        loaded = PeftModel.from_pretrained(nn.Sequential(nn.Linear(3, 2)), str(root))
        assert loaded.peft_config["default"].base_model_name_or_path == "org/base"


def test_post_training_uses_new_run_and_reports_failed_copy(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for filename in ("train.sh", "setup_env.sh"):
        shutil.copy(PROJECT_ROOT / "scripts" / filename, scripts)
    config = tmp_path / "configs/sft/custom.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "model: mock/base\noutput_dir: outputs/special\ndataset: train.jsonl\n"
    )
    (tmp_path / "train.jsonl").write_text('{"input":"html","output":{"x":1}}')
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/system_prompt.masked.txt").write_text("training prompt")
    old = tmp_path / "outputs/special/v9-older/checkpoint-100"
    old.mkdir(parents=True)
    # Simulate training locally. Intercept the upload CLI before it touches the Hub.
    swift = tmp_path / "swift"
    swift.write_text("""#!/bin/sh
set -eu
test "$RUN" != none || exit 0
mkdir -p "outputs/special/$RUN/checkpoint-200"
echo current > "outputs/special/$RUN/checkpoint-200/weights"
""")
    python = tmp_path / "python"
    python.write_text("""#!/bin/sh
if [ "$1" = -m ] && [ "$2" = depth.data.upload ]; then
    printf '%s\\n' "$@" > upload-args
    exit 0
fi
exec "$REAL_PYTHON" "$@"
""")
    for exe in (swift, python):
        exe.chmod(0o755)

    def run(name, **overrides):
        return subprocess.run(
            [
                shutil.which("bash") or "bash",
                "scripts/train.sh",
                "--skip-download",
                str(config),
            ],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "PATH": os.pathsep.join([str(tmp_path), "/usr/bin", "/bin"]),
                "REAL_PYTHON": sys.executable,
                "PYTHONPATH": str(PROJECT_ROOT / "src"),
                "NPROC_PER_NODE": "1",
                "CUDA_VISIBLE_DEVICES": "0",
                "ARTIFACT_DIR": str(tmp_path / "artifacts"),
                "HF_HUB_MODEL_ID": "org/mock",
                "RUN": name,
                **overrides,
            },
            text=True,
            capture_output=True,
        )

    args_file = tmp_path / "upload-args"
    result = run("none")
    assert result.returncode != 0 and "found 0" in result.stderr
    assert not args_file.exists()

    result = run("v10-current")
    assert result.returncode == 0, result.stderr
    args = args_file.read_text().splitlines()
    assert args[args.index("--run-dir") + 1] == str(
        tmp_path.resolve() / "outputs/special/v10-current"
    )
    copied = tmp_path / "artifacts/special"
    assert (
        copied / "v10-current/checkpoint-200/weights"
    ).read_text().strip() == "current"
    assert not (copied / "v9-older").exists()

    assert args[args.index("--base-model") + 1] == "mock/base"
    args_file.unlink()
    local = tmp_path / "models" / "base"
    local.mkdir(parents=True)
    result = run("v11-local", MODEL_PATH=str(local))
    assert result.returncode != 0 and "HF_MODEL_REPO" in result.stderr
    assert not (tmp_path / "outputs/special/v11-local").exists()
    result = run("v11-local", MODEL_PATH=str(local), HF_MODEL_REPO="org/base")
    assert result.returncode == 0, result.stderr
    args = args_file.read_text().splitlines()
    assert args[args.index("--base-model") + 1] == "org/base"
    args_file.unlink()
    cp = tmp_path / "cp"
    cp.write_text("#!/bin/sh\nexit 19\n")
    cp.chmod(0o755)
    result = run("v12-copy-failure")
    assert result.returncode != 0 and "copy failed" in result.stderr
    assert "Artifact copy complete" not in result.stdout
    assert not args_file.exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
