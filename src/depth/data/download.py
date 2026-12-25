"""
CLI tool to download datasets from the HuggingFace Hub.

Usage:
    python -m depth.data.download --repo StudioDesign/NEST-Bench --convert
    python -m depth.data.download --repo StudioDesign/NEST-Bench --files test.jsonl --convert
    python -m depth.data.download --repo your-org/your-dataset --output datasets/train
    python -m depth.data.download --repo your-org/your-dataset --files train.jsonl val.jsonl

Options:
    --repo REPO         HuggingFace dataset repository (also via env var HF_DATASET_REPO)
    --revision REV      Revision (branch/tag/commit, default: main)
    --output PATH       Output directory (default: ./datasets)
    --files FILE...     Files to download (default: all files)
    --convert           Convert to ms-swift (messages) format
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)

from depth.data import parse_target, section_pairs
from depth.prompt import MASKED_PROMPT_PATH, build_prompt

logger = logging.getLogger(__name__)
NEST_BENCH_COUNTS = {"train.jsonl": 5006, "test.jsonl": 1251}
NEST_BENCH_DOCUMENTS = (Path("LICENSE.md"), Path("THIRD_PARTY_NOTICES.md"))


def _check_solution(row: dict, gold: str, path: Path, index: int) -> None:
    """Reject stale targets before ms-swift removes the assistant message."""
    if "messages" in row and row["messages"][-1].get("role") != "assistant":
        raise ValueError(f"{path}: expected a final assistant target at pair {index}")
    existing = row.get("solution", gold)
    if existing == gold:
        return
    if isinstance(existing, str):
        # JSON serialization distinguishes booleans, numbers and strings.
        try:
            parsed = parse_target(existing)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{path}: invalid solution at pair {index}") from exc
        if json.dumps(parsed, sort_keys=True) == json.dumps(
            parse_target(gold), sort_keys=True
        ):
            return
    raise ValueError(f"{path}: missing or conflicting solution at pair {index}")


def prepare_training_split(
    source: Path, temporary: Path, *, include_solution: bool = True
) -> Path:
    """Normalize raw pairs for SFT or GRPO without changing the user's split."""
    count = 0
    for count, (row, _, gold) in enumerate(section_pairs(source), 1):
        if "messages" not in row or (include_solution and "solution" not in row):
            return convert_to_messages_format(
                source, temporary, include_solution=include_solution
            )
        _check_solution(row, gold, source, count)
    if not count:
        raise ValueError(f"{source}: empty training split")
    return source


prepare_grpo_split = prepare_training_split


def convert_to_messages_format(
    input_file: Path | str,
    output_file: Path | str | None = None,
    *,
    overwrite: bool = False,
    expected_count: int | None = None,
    include_solution: bool | None = None,
) -> Path:
    """
    Convert a dataset to ms-swift messages format.

    Raw NEST-Bench pair:
        {"input": "<HTML>", "output": "<JSON>", ...}

    Output format (ms-swift):
        {"messages": [{"role": "user", "content": "<HTML>"}, {"role": "assistant", "content": "<JSON>"}]}
        Training rows also carry the target JSON in the solution field.

    Args:
        input_file: Input JSONL file path
        output_file: Output file path (default: overwrite the input file)
        overwrite: Whether to overwrite an existing output file
        expected_count: Required number of pairs for a published split
        include_solution: Keep a separate GRPO reward target (default for train.jsonl)

    Returns:
        Path to the converted file
    """
    input_file = Path(input_file)
    output_file = Path(output_file) if output_file else input_file
    if include_solution is None:
        include_solution = input_file.name == "train.jsonl"

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    if output_file.exists() and output_file != input_file and not overwrite:
        raise FileExistsError(f"Output file already exists: {output_file}")

    # Only replace the destination once every row has been validated and written.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_file.parent) as staging:
        temporary = Path(staging) / output_file.name
        with temporary.open("w", encoding="utf-8") as stream:
            count = 0
            for row, html, gold in section_pairs(input_file):
                _check_solution(row, gold, input_file, count + 1)
                converted: dict = row
                if "messages" not in row:
                    converted = {
                        "messages": [
                            {"role": "user", "content": html},
                            {"role": "assistant", "content": gold},
                        ]
                    }
                if include_solution:
                    converted["solution"] = gold
                stream.write(json.dumps(converted, ensure_ascii=False) + "\n")
                count += 1
            if not count:
                raise ValueError(f"{input_file}: empty dataset")
            if expected_count is not None and count != expected_count:
                raise ValueError(
                    f"{input_file}: expected {expected_count} sections, got {count}"
                )
        temporary.replace(output_file)
    logger.info("Wrote %d sections to %s", count, output_file)
    return output_file


def _install_files(staged: Path, output_dir: Path, files: list[Path]) -> None:
    """Keep a rollback copy for each replacement until all files are installed."""
    with ExitStack() as rollback:
        for name in files:
            destination = output_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                if destination.is_dir():
                    raise IsADirectoryError(destination)
                backup = staged.parent / "previous" / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(destination, backup, follow_symlinks=False)
                except OSError:
                    shutil.copy2(destination, backup, follow_symlinks=False)
                rollback.callback(backup.replace, destination)
            else:
                rollback.callback(destination.unlink, missing_ok=True)
            (staged / name).replace(destination)
        rollback.pop_all()


def download_from_hf(
    repo_id: str,
    output_dir: Path,
    *,
    files: list[str] | None = None,
    revision: str = "main",
    convert: bool = False,
) -> list[Path]:
    """Download dataset files from the HuggingFace Hub.

    NEST-Bench splits include the masked prompt, agreement and third-party
    notices from the same commit, even when selecting a single split.

    Args:
        repo_id: HuggingFace repository ID (e.g. "your-org/your-dataset")
        output_dir: Output directory
        files: List of file names to download (None = all files in the repo)
        revision: Revision (branch/tag/commit)
        convert: Convert the downloaded splits before installing them

    Returns:
        List of downloaded file paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    counts = NEST_BENCH_COUNTS if repo_id.lower() == "studiodesign/nest-bench" else {}
    if counts:
        # A branch or tag can move between downloads. Pin all files to one commit.
        commit = api.dataset_info(repo_id, revision=revision).sha
        if not commit:
            raise ValueError(f"Could not resolve {repo_id} revision {revision}")
        revision = commit
        logger.info("NEST-Bench revision: %s", revision)

    full_download = files is None
    if files is None:
        repo_files = api.list_repo_files(
            repo_id, repo_type="dataset", revision=revision
        )
        # Exclude meta files such as .gitattributes
        files = [f for f in repo_files if not f.startswith(".")]

    names = list(dict.fromkeys(map(Path, files)))
    for name in names:
        if name.is_absolute() or ".." in name.parts or not name.parts:
            raise ValueError(f"Expected a relative dataset filename: {name}")
    splits = [
        name for name in names if name.as_posix() in (*NEST_BENCH_COUNTS, "val.jsonl")
    ]
    if full_download:
        missing = counts.keys() - {name.name for name in splits}
        if missing:
            raise ValueError(
                f"Missing downloaded split(s): {', '.join(sorted(missing))}"
            )
    if counts and splits and MASKED_PROMPT_PATH not in names:
        names.append(MASKED_PROMPT_PATH)
    if not full_download and any(split.name in counts for split in splits):
        names.extend(doc for doc in NEST_BENCH_DOCUMENTS if doc not in names)
    if convert and not splits:
        raise ValueError(
            "No train.jsonl, test.jsonl or val.jsonl downloaded for conversion"
        )

    # Hub writes directly into local_dir, so isolate even the first network write.
    with TemporaryDirectory(dir=output_dir) as staging:
        staged = Path(staging) / "incoming"
        staged.mkdir()
        for i, name in enumerate(names, 1):
            logger.info("Downloading [%d/%d]: %s", i, len(names), name)
            hf_hub_download(
                repo_id=repo_id,
                filename=name.as_posix(),
                repo_type="dataset",
                revision=revision,
                local_dir=staged,
            )

        if counts and MASKED_PROMPT_PATH in names:
            prompt = build_prompt(prompt_file=staged / MASKED_PROMPT_PATH)
            # A partial update must not silently change the other split's prompt.
            retained = any(
                (output_dir / name).is_file() and Path(name) not in names
                for name in counts
            )
            current = output_dir / MASKED_PROMPT_PATH
            if retained and (
                not current.is_file() or current.read_text(encoding="utf-8") != prompt
            ):
                raise ValueError(
                    "Prompt mismatch. Download both splits or use a fresh directory."
                )
        for name in splits:
            path = staged / name
            expected = counts.get(name.name)
            if convert:
                convert_to_messages_format(path, expected_count=expected)
            elif expected is not None:
                count = sum(1 for _ in section_pairs(path))
                if count != expected:
                    raise ValueError(
                        f"{path}: expected {expected} sections, got {count}"
                    )
        _install_files(staged, output_dir, names)
    return [output_dir / name for name in names]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download a dataset from the HuggingFace Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=os.getenv("HF_DATASET_REPO"),
        help="HuggingFace dataset repository (can also be set via env var HF_DATASET_REPO)",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Revision (branch/tag/commit, default: main)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./datasets"),
        help="Output directory (default: ./datasets)",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Files to download (default: all). NEST-Bench splits include the masked prompt, agreement and third-party notices.",
    )
    parser.add_argument(
        "--convert",
        action="store_true",
        help="Convert to ms-swift format (messages format)",
    )

    return parser.parse_args()


def run_download(args: argparse.Namespace) -> int:
    """Run the download and post-processing."""
    if not args.repo:
        print(
            "Error: specify --repo or the env var HF_DATASET_REPO",
            file=sys.stderr,
        )
        return 1

    downloaded = download_from_hf(
        repo_id=args.repo,
        output_dir=args.output,
        files=args.files,
        revision=args.revision,
        convert=args.convert,
    )

    print(f"Downloaded {len(downloaded)} files: {args.output}")
    return 0


def main() -> int:
    """Main entry point."""
    args = parse_args()

    try:
        return run_download(args)
    except RepositoryNotFoundError:
        print(
            f"Error: repository not found: {args.repo}",
            file=sys.stderr,
        )
        print(
            "Hint: check the repository name, or set HF_TOKEN for private repositories",
            file=sys.stderr,
        )
        return 1
    except EntryNotFoundError as e:
        print(f"Error: file not found: {e}", file=sys.stderr)
        return 1
    except HfHubHTTPError as e:
        print(
            f"Error: failed to communicate with the HuggingFace Hub: {e}",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
