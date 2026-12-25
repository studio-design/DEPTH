"""Ablation-only sub-rewards: R_format and R_path (paper Appendix A).

DEPTH trains on the single reward ``R_kv`` (see ``depth.reward.kv_f1``). These
two sub-rewards exist only to reproduce the seven-config reward lattice in
Appendix A; enable them by setting ``REWARD_W1`` (R_format) / ``REWARD_W2``
(R_path) > 0 (see ``depth.reward.plugin``).

- ``R_format`` : gate reward, parse + ``<think>`` tags -> {0.0, 0.5, 1.0}
- ``R_path``   : multiset Jaccard over structural SiteDOM node signatures
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from depth.json_tree import try_parse
from depth.responses import extract_after_think


def has_thinking_tags(completion: str) -> bool:
    """True iff both ``<think>`` and ``</think>`` are present."""
    return "<think>" in completion and "</think>" in completion


def compute_format_reward(completion: str) -> tuple[float, Any]:
    """R_format gate. Returns (reward, parsed_obj) to avoid re-parsing downstream.

    parse fail -> 0.0; parse ok without think tags -> 0.5; both -> 1.0.
    """
    json_text, _ = extract_after_think(completion)
    parsed, ok = try_parse(json_text)
    if not ok:
        return 0.0, None
    return (1.0 if has_thinking_tags(completion) else 0.5), parsed


def get_node_signature(node: dict) -> str:
    """Structural signature of a SiteDOM node: content.type, else child count, else ref type."""
    content = node.get("content")
    if isinstance(content, dict) and content.get("type"):
        return content["type"]
    num_children = len(node.get("children", []))
    if num_children > 0:
        return f"node({num_children})"
    node_type = node.get("type", "")
    return f"ref:{node_type}" if node_type else "empty"


def extract_paths(node: dict, prefix: str = "") -> list[str]:
    """Reproduce the paths used in the structural reward ablations.

    Each view starts at depth 0. We index children and recurse on grandchildren,
    so only siblings with repeated signatures at odd depths receive suffixes.
    At even depths, identical paths retain their multiplicity in the multiset.
    """
    sig = get_node_signature(node)
    current_path = f"{prefix}/{sig}" if prefix else sig
    paths = [current_path]
    children = node.get("children", [])
    if not children:
        return paths

    sig_counter: Counter[str] = Counter(get_node_signature(c) for c in children)
    sig_index: Counter[str] = Counter()
    for child in children:
        csig = get_node_signature(child)
        if sig_counter[csig] > 1:
            sig_index[csig] += 1
            indexed_sig = f"{csig}#{sig_index[csig]}"
        else:
            indexed_sig = csig
        child_path = f"{current_path}/{indexed_sig}"
        paths.append(child_path)
        for grandchild in child.get("children", []):
            paths.extend(extract_paths(grandchild, prefix=child_path))
    return paths


def extract_all_paths(obj: dict) -> list[str]:
    """Signature paths over all ``pages`` and ``symbols`` views."""
    all_paths: list[str] = []
    for i, page in enumerate(obj.get("pages", [])):
        view = page.get("view")
        if view:
            all_paths.extend(extract_paths(view, prefix=f"page{i}"))
    for i, symbol in enumerate(obj.get("symbols", [])):
        view = symbol.get("view")
        if view:
            all_paths.extend(extract_paths(view, prefix=f"sym{i}"))
    return all_paths


def jaccard_multiset(a: list[str], b: list[str]) -> float:
    """Multiset Jaccard coefficient."""
    ca, cb = Counter(a), Counter(b)
    intersection = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return intersection / union if union > 0 else 0.0


def compute_path_similarity(pred_obj: Any, gold_obj: Any) -> float:
    """R_path: structural Jaccard over node signatures (values ignored)."""
    try:
        pred_paths = extract_all_paths(pred_obj)
        gold_paths = extract_all_paths(gold_obj)
    except Exception:  # incl. RecursionError on deep nesting
        return 0.0
    if not pred_paths and not gold_paths:
        return 1.0
    return jaccard_multiset(pred_paths, gold_paths)
