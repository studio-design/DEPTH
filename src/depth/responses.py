"""Model-response handling shared across evaluation and reward code.

Strips the reasoning prefix (``<think>...</think>``) and markdown code fences
from raw completions, and loads ``generations.jsonl`` produced by inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Collection, Iterator
from pathlib import Path

from depth.data import parse_target, section_pairs


def extract_after_think(text: str) -> tuple[str, bool]:
    """Return ``(text after the last </think>, think_tags_present)``.

    When no ``</think>`` is found the original text is returned with ``False``.
    The result is not stripped; callers strip when needed.
    """
    tag = "</think>"
    pos = text.rfind(tag)
    if pos == -1:
        return text, False
    return text[pos + len(tag) :], True


def strip_code_block(text: str) -> str:
    """Remove a surrounding markdown code fence (```json ... ```), if present."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    first_newline = stripped.find("\n")
    if first_newline == -1:
        return stripped
    stripped = stripped[first_newline + 1 :]
    if stripped.rstrip().endswith("```"):
        stripped = stripped.rstrip()[: -len("```")].rstrip()
    return stripped


def extract_input_html(record: dict) -> str | None:
    """Get the section from the single user turn, excluding system instructions."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    users = [
        msg.get("content")
        for msg in messages
        if isinstance(msg, dict) and msg.get("role") == "user"
    ]
    if len(users) == 1 and isinstance(users[0], str):
        return users[0]
    # A single unlabelled message is also accepted by older exports.
    if (
        len(messages) == 1
        and isinstance(messages[0], dict)
        and "role" not in messages[0]
    ):
        content = messages[0].get("content")
        if isinstance(content, str):
            return content
    return None


def json_text(value: object) -> str:
    """Accept either serialized JSON or a JSON value from a structured API."""
    return value if isinstance(value, str) else json.dumps(value)


def prediction_text(response: object, *, strip_fences: bool = True) -> str:
    """Remove wrappers only from textual completions, never from JSON leaf values."""
    if not isinstance(response, str):
        return json_text(response)
    text, _ = extract_after_think(response)
    return strip_code_block(text.strip()) if strip_fences else text.strip()


def iter_jsonl(path: Path, max_samples: int | None = None) -> Iterator[dict]:
    """Read nonempty JSONL rows without silently changing the denominator."""
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL row") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected an object")
            yield record
            count += 1
            if count == max_samples:
                break


def add_reference_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reference",
        type=Path,
        help="Original test split (raw pairs, converted messages or a complete labeled run)",
    )
    group.add_argument(
        "--allow-partial",
        action="store_true",
        help="Score a subset without checking its coverage against a reference split",
    )


def case_id(record: dict) -> str:
    """Keep the original gold-derived identifiers used by the paired bootstrap."""
    canonical = json.dumps(
        parse_target(json_text(record.get("labels"))),
        sort_keys=True,
        ensure_ascii=False,
    )
    return "case_" + hashlib.md5(canonical.encode("utf-8")).hexdigest()[:16]


def _reference_rows(path: Path) -> Iterator[tuple[str, str]]:
    """A labeled run stores gold in labels, even if messages include a generated answer."""
    first = next(iter_jsonl(path), {})
    if "labels" in first:
        for record in iter_jsonl(path):
            html = extract_input_html(record)
            if not html or not html.strip():
                raise ValueError(f"{path}: expected one HTML user message")
            yield case_id(record), html
    else:
        for _, html, target in section_pairs(path):
            yield case_id({"labels": target}), html


def aligned_runs(
    paths: list[Path],
    reference: Path | None,
    *,
    transformed_inputs: Collection[Path] = (),
    max_samples: int | None = None,
    response_key: str = "response",
    ground_truth_key: str = "labels",
    require_html: bool = True,
    reference_limit: int | None = None,
) -> Iterator[tuple[int, str, int | None, dict]]:
    """Yield run number, case ID, reference index and record with original HTML.

    Check both the input and the label by default. Only explicitly named runs
    with transformed prompts recover the original HTML by unique gold JSON.
    """
    if transformed_inputs and reference is None:
        raise ValueError("--transformed-input requires --reference")
    if reference_limit is not None and reference_limit < 1:
        raise ValueError("reference_limit must be positive")
    expected: dict[str, str | None] = {}
    if reference is not None:
        for sid, html in _reference_rows(reference):
            if sid in expected:
                raise ValueError(f"{reference}: duplicate reference {sid}")
            expected[sid] = html
            if len(expected) == reference_limit:
                break
        if not expected:
            raise ValueError(f"{reference}: empty reference")
    positions = {sid: i for i, sid in enumerate(expected)}
    for gen_id, path in enumerate(paths):
        if any(path.samefile(other) for other in paths[:gen_id]):
            raise ValueError(f"Repeated generation file: {path}")
        seen: dict[str, str | None] = {}
        for index, record in enumerate(iter_jsonl(path, max_samples), 1):
            if record.get(response_key) is None:
                raise ValueError(f"{path}: row {index}: missing {response_key}")
            try:
                sid = case_id({"labels": record.get(ground_truth_key)})
            except (ValueError, RecursionError) as exc:
                raise ValueError(
                    f"{path}: row {index}: invalid {ground_truth_key}"
                ) from exc
            if sid in seen:
                raise ValueError(f"{path}: duplicate case id {sid}")
            html = extract_input_html(record)
            if require_html and (not html or not html.strip()):
                raise ValueError(f"{path}: missing input HTML for {sid}")
            if expected:
                if sid not in expected:
                    raise ValueError(f"{path}: unknown reference {sid}")
                if path in transformed_inputs:
                    html = expected[sid]
                    record = dict(record, messages=[{"role": "user", "content": html}])
                elif html != expected[sid]:
                    raise ValueError(f"{path}: input HTML differs for {sid}")
            seen[sid] = html
            yield gen_id, sid, positions.get(sid), record
        if expected and seen.keys() != expected.keys():
            raise ValueError(
                f"{path}: case set differs from the reference or previous run "
                f"(missing {len(expected) - len(seen)} reference pair(s))"
            )
        if not seen:
            raise ValueError(f"{path}: empty generation file")
        if not expected:
            expected = seen


def load_generations(
    filepath: Path,
    response_key: str = "response",
    ground_truth_key: str = "labels",
    do_strip_code_block: bool = False,
    *,
    reference: Path | None = None,
    validate: bool = False,
    reference_limit: int | None = None,
) -> tuple[list[str], list[str]]:
    """Load predictions and ground truths from a ``generations.jsonl`` file.

    Reasoning prefixes are removed from each response; code fences are stripped
    when ``do_strip_code_block`` is set (used for API model outputs).
    """
    predictions: list[str] = []
    ground_truths: list[str] = []
    if reference is not None or validate:
        records = (
            record
            for _, _, _, record in aligned_runs(
                [filepath],
                reference,
                reference_limit=reference_limit,
                response_key=response_key,
                ground_truth_key=ground_truth_key,
                require_html=reference is not None,
            )
        )
    else:
        records = iter_jsonl(filepath)
    for index, item in enumerate(records, 1):
        if item.get(response_key) is None:
            raise ValueError(f"{filepath}: row {index}: missing {response_key}")
        predictions.append(
            prediction_text(item[response_key], strip_fences=do_strip_code_block)
        )
        if ground_truth_key not in item:
            continue
        gt = item[ground_truth_key]
        if gt is None or (isinstance(gt, str) and gt.strip() in ("", "null")):
            raise ValueError(f"{filepath}: row {index}: empty {ground_truth_key}")
        ground_truths.append(json_text(gt))
    if ground_truths and len(ground_truths) != len(predictions):
        raise ValueError(
            f"{filepath}: {ground_truth_key} present for only "
            f"{len(ground_truths)}/{len(predictions)} predictions"
        )
    return predictions, ground_truths
