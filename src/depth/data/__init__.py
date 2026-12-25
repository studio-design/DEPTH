"""Read NEST-Bench pairs from either dataset representation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from depth.json_tree import try_parse


def parse_target(text: str) -> dict | list:
    """Validate the JSON tree independently of the evaluation schema."""
    target, ok = try_parse(text)
    if not ok or not isinstance(target, (dict, list)):
        raise ValueError("Expected a JSON object or array as target")
    return target


def section_pairs(path: Path) -> Iterator[tuple[dict, str, str]]:
    """Yield each original row with its single HTML input and target JSON text."""
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL row") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected an object")
            if "messages" in row:
                messages = row["messages"]
                if not isinstance(messages, list) or not all(
                    isinstance(m, dict) for m in messages
                ):
                    raise ValueError(f"{path}:{line_no}: invalid messages")
                users = [m.get("content") for m in messages if m.get("role") == "user"]
                targets = [
                    m.get("content") for m in messages if m.get("role") == "assistant"
                ]
                if len(users) != 1 or len(targets) != 1:
                    raise ValueError(
                        f"{path}:{line_no}: expected one user and one assistant"
                    )
                html, gold = users[0], targets[0]
            else:
                html, gold = row.get("input"), row.get("output")
                if isinstance(gold, (dict, list)):
                    gold = json.dumps(gold, ensure_ascii=False)
            if (
                not isinstance(html, str)
                or not html.strip()
                or not isinstance(gold, str)
                or not gold.strip()
            ):
                raise ValueError(
                    f"{path}:{line_no}: expected nonempty input and output"
                )
            try:
                parse_target(gold)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid target JSON") from exc
            yield row, html, gold
