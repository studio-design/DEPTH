"""JSON tree primitives shared by NEST-Bench metrics and GRPO rewards.

A single definition of path / leaf extraction and F1 is used by both the
evaluation metrics (TSF, KVF, F1_in/F1_out in ``depth.metrics.nest_bench``) and
the reward functions (``depth.reward.kv_f1`` / ``depth.reward.ablation``), so
training and evaluation agree on what a (path, value) pair is.
"""

from __future__ import annotations

import json
import math
from typing import Any


def _finite_float(token: str) -> float:
    # parse_constant catches NaN and ±Infinity; parse_float also catches 1e400.
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def try_parse(text: str) -> tuple[Any | None, bool]:
    """Decode finite JSON values. The success flag distinguishes null from failure."""
    try:
        obj = json.loads(text, parse_constant=_finite_float, parse_float=_finite_float)
        return obj, True
    except (ValueError, TypeError, RecursionError):
        # ValueError also covers integers beyond the decoder's digit limit.
        return None, False


def _field_path(prefix: str, key: str) -> str:
    """Quote keys containing path delimiters so a literal key cannot mimic nesting."""
    if "." in key or "[" in key or "]" in key:
        return f"{prefix}[{json.dumps(key, ensure_ascii=False)}]"
    return f"{prefix}.{key}"


def _traverse(obj: Any, prefix: str, include_values: bool) -> Any:
    """Walk every node (including intermediate dict/list) of a JSON value.

    With ``include_values`` it returns ``{path: value}`` and records list items
    too; without it returns the set of dict-key paths only (list indices are
    visited but not emitted as paths). TSF uses the latter. KVF uses the primitive
    values returned by leaf_values.
    """
    result: Any = {} if include_values else set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = _field_path(prefix, key)
            if include_values:
                result[path] = value
            else:
                result.add(path)
            result.update(_traverse(value, path, include_values))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            if include_values:
                result[path] = item
            result.update(_traverse(item, path, include_values))
    return result


def field_paths(obj: Any, prefix: str = "$") -> set[str]:
    """All field paths of ``obj`` (the value-independent TSF universe)."""
    return _traverse(obj, prefix, include_values=False)


def field_values(obj: Any, prefix: str = "$") -> dict[str, Any]:
    """All field paths mapped to their values, including intermediate nodes."""
    return _traverse(obj, prefix, include_values=True)


def leaf_values(obj: Any, prefix: str = "$") -> dict[str, Any]:
    """Paths mapped to primitive (leaf) values only; intermediate dict/list are excluded.

    Counting containers would penalize one wrong value at each scored ancestor.
    """
    result: dict[str, Any] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = _field_path(prefix, key)
            if isinstance(value, (dict, list)):
                result.update(leaf_values(value, path))
            else:
                result[path] = value
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            if isinstance(item, (dict, list)):
                result.update(leaf_values(item, path))
            else:
                result[path] = item
    return result


def value_repr(value: Any) -> str:
    """Canonical string form of a value so that e.g. ``1`` and ``"1"`` stay distinct."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def kv_pairs(obj: Any) -> set[tuple[str, str]]:
    """Set of ``(path, value_repr)`` pairs at primitive leaves for KVF and the GRPO reward."""
    return {(path, value_repr(v)) for path, v in leaf_values(obj).items()}


def f1(pred: set, gold: set) -> float:
    """Set F1. Both empty -> 1.0; exactly one empty or no overlap -> 0.0."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    precision = tp / len(pred)
    recall = tp / len(gold)
    return 2 * precision * recall / (precision + recall)


def _view_depth_width(node: dict, depth: int = 0) -> tuple[int, int]:
    """Max depth (edges) and max BFS-level width of a SiteDOM ``view`` subtree."""
    children = node.get("children", [])
    if not children:
        return depth, 1
    max_depth = depth
    level_widths: dict[int, int] = {depth: 1}

    def _traverse(n: dict, d: int) -> None:
        nonlocal max_depth
        kids = n.get("children", [])
        if not kids:
            max_depth = max(max_depth, d)
            return
        child_depth = d + 1
        level_widths[child_depth] = level_widths.get(child_depth, 0) + len(kids)
        max_depth = max(max_depth, child_depth)
        for kid in kids:
            _traverse(kid, child_depth)

    _traverse(node, depth)
    return max_depth, max(level_widths.values())


def tree_depth_width(obj: dict) -> tuple[int, int]:
    """Max tree depth and width over all ``pages`` and ``symbols`` views of a SiteDOM document.

    Used to stratify metrics by structural complexity (Section 5.3 of the paper).
    """
    max_depth = max_width = 0
    for container in (*obj.get("pages", []), *obj.get("symbols", [])):
        view = container.get("view")
        if view:
            d, w = _view_depth_width(view)
            max_depth = max(max_depth, d)
            max_width = max(max_width, w)
    return max_depth, max_width
