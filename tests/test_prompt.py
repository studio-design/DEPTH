"""Unit tests for depth.prompt."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from depth.prompt import (  # noqa: E402
    DEFAULT_MASKED_PROMPT,
    build_prompt,
    main,
)


class TestBuildPrompt:
    def test_reads_specified_prompt_file(self, tmp_path: Path):
        f = tmp_path / "prompt.txt"
        f.write_text("SYSTEM PROMPT body", encoding="utf-8")
        assert build_prompt(prompt_file=f) == "SYSTEM PROMPT body"

    def test_writes_to_output_path(self, tmp_path: Path):
        src = tmp_path / "prompt.txt"
        src.write_text("OUT body", encoding="utf-8")
        out = tmp_path / "built.md"
        result = build_prompt(out, prompt_file=src)
        assert result == "OUT body"
        assert out.read_text(encoding="utf-8") == "OUT body"

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            build_prompt(prompt_file=tmp_path / "does_not_exist.txt")

    def test_default_reads_only_the_downloaded_prompt(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        legacy = tmp_path / "prompts/system_prompt.masked.txt"
        legacy.parent.mkdir()
        legacy.write_text("stale")
        with pytest.raises(FileNotFoundError, match="StudioDesign/NEST-Bench"):
            build_prompt()
        assert DEFAULT_MASKED_PROMPT == Path(
            "datasets/prompts/system_prompt.masked.txt"
        )
        DEFAULT_MASKED_PROMPT.parent.mkdir(parents=True)
        DEFAULT_MASKED_PROMPT.write_text("two shots\n")
        assert build_prompt() == "two shots\n"

    def test_empty_prompt_raises(self, tmp_path):
        prompt = tmp_path / "blank.txt"
        prompt.write_text("  \n")
        with pytest.raises(ValueError, match="Empty system prompt"):
            build_prompt(prompt_file=prompt)


class TestMain:
    def test_main_prints_to_stdout_when_no_output(self, tmp_path, capsys, monkeypatch):
        src = tmp_path / "prompt.txt"
        src.write_text("STDOUT body", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["depth.prompt", "--prompt-file", str(src)])
        main()
        out = capsys.readouterr().out
        # print() appends a trailing newline to the file contents.
        assert out == "STDOUT body\n"

    def test_main_writes_output_file(self, tmp_path, capsys, monkeypatch):
        src = tmp_path / "prompt.txt"
        src.write_text("FILE body", encoding="utf-8")
        out_file = tmp_path / "built.md"
        monkeypatch.setattr(
            sys,
            "argv",
            ["depth.prompt", "--prompt-file", str(src), "--output", str(out_file)],
        )
        main()
        assert out_file.read_text(encoding="utf-8") == "FILE body"
        assert capsys.readouterr().out == ""
