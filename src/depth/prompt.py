#!/usr/bin/env python3
"""Return the unified system prompt for HTML to SiteDOM conversion.

The masked two-example prompt is distributed with the NEST-Bench dataset
(paper Appendix F). Download it with the split from the same revision.

Usage:
    python -m depth.prompt
    python -m depth.prompt --output datasets/built.txt
"""

import argparse
from pathlib import Path

MASKED_PROMPT_PATH = Path("prompts/system_prompt.masked.txt")
DEFAULT_MASKED_PROMPT = Path("datasets") / MASKED_PROMPT_PATH


def build_prompt(
    output_path: Path | None = None,
    *,
    prompt_file: Path | None = None,
) -> str:
    """Read and return the masked unified prompt (system_prompt.masked.txt).

    Args:
        output_path: Output file path (None to only return the string).
        prompt_file: Prompt file (default: ``datasets/prompts/system_prompt.masked.txt``).

    Raises:
        FileNotFoundError: If the prompt file does not exist.
        ValueError: If the prompt is empty.
    """
    masked = Path(prompt_file) if prompt_file is not None else DEFAULT_MASKED_PROMPT
    if not masked.exists():
        raise FileNotFoundError(
            f"prompt file not found: {masked}. "
            "Download the split and prompt together from StudioDesign/NEST-Bench."
        )

    result = masked.read_text(encoding="utf-8")
    if not result.strip():
        raise ValueError(f"Empty system prompt: {masked}")
    if output_path:
        Path(output_path).write_text(result, encoding="utf-8")
    return result


def write_swift_prompt(split: Path, directory: Path) -> Path:
    """Keep the two examples out of process arguments and match the measured prompt."""
    prompt = build_prompt(prompt_file=split.parent / MASKED_PROMPT_PATH)
    path = directory / "system.txt"
    # ms-swift reads a .txt path verbatim. Shell substitution removed trailing LFs.
    path.write_text(prompt.rstrip("\n"), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Output the masked unified prompt (system_prompt.masked.txt)"
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Prompt file (default: datasets/prompts/system_prompt.masked.txt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path (default: stdout)",
    )
    args = parser.parse_args()

    result = build_prompt(args.output, prompt_file=args.prompt_file)
    if not args.output:
        print(result)


if __name__ == "__main__":
    main()
