"""R_kv: the DEPTH GRPO reward.

DEPTH uses F1 over exact leaf (path, value) pairs as its only task reward.
The caller assigns zero to invalid JSON. Leaf paths constrain the structure
when they identify ancestors uniquely. Empty containers have no leaves.
The format and structure rewards are used in the ablation in Appendix A.

The evaluation metric KVF uses the same leaf pairs. JSON serialization keeps
boolean, numeric and string values distinct.
"""

from __future__ import annotations

from typing import Any

from depth.json_tree import f1, kv_pairs


def compute_kv_f1(pred_obj: Any, gold_obj: Any) -> float:
    """R_kv: F1 over leaf (path, value) pairs. Both empty -> 1.0."""
    try:
        return f1(kv_pairs(pred_obj), kv_pairs(gold_obj))
    except RecursionError:
        return 0.0
