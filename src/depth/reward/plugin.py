"""ms-swift GRPO reward plugin for DEPTH (HTML-to-JSON).

Registers ``json_kv_f1`` as a ms-swift reward function. By default it scores the
single DEPTH reward ``R_kv`` (``depth.reward.kv_f1``); setting ``REWARD_W1`` /
``REWARD_W2`` > 0 mixes in the Appendix A ablation sub-rewards ``R_format`` /
``R_path`` (``depth.reward.ablation``) under the weighted sum, in this order:

    R = w1 * R_format + w2 * R_path + w3 * R_kv

The DEPTH recipe uses ``R_kv`` alone, so the default weights are
``(0.0, 0.0, 1.0)``. Weights are read from the environment and normalised to
sum to 1:
    REWARD_W1 (R_format, default 0.0)
    REWARD_W2 (R_path,   default 0.0)
    REWARD_W3 (R_kv,     default 1.0)

ms-swift passes one JSON string in the solution column per completion.
Only the format-only ablation can run without this column.

Usage:
    swift rlhf --external_plugins src/depth/reward/plugin.py \\
        --reward_funcs json_kv_f1 ...
"""

from __future__ import annotations

import logging
import os
from collections import deque

from depth.data import parse_target
from depth.reward.ablation import compute_format_reward, compute_path_similarity
from depth.reward.kv_f1 import compute_kv_f1

logger = logging.getLogger(__name__)

DEFAULT_W1 = 0.0
DEFAULT_W2 = 0.0
DEFAULT_W3 = 1.0
# Sliding window for the smoothed composite/step/* metrics (~one GRPO step).
DEFAULT_WINDOW_SIZE = 2048


def compute_composite_reward(
    completion: str,
    ground_truth: str,
    w1: float = DEFAULT_W1,
    w2: float = DEFAULT_W2,
    w3: float = DEFAULT_W3,
) -> tuple[float, dict[str, float]]:
    """Weighted sum R = w1*R_format + w2*R_path + w3*R_kv with the parsed sub-rewards."""
    r_format, pred_obj = compute_format_reward(completion)
    if not w2 and not w3:
        return w1 * r_format, {"r_format": r_format, "r_path": 0.0, "r_kv": 0.0}
    gold_obj = parse_target(ground_truth)
    # JSON null parses to None and follows the same leaf rules as other scalars.
    if r_format == 0.0:
        return 0.0, {"r_format": 0.0, "r_path": 0.0, "r_kv": 0.0}
    r_path = compute_path_similarity(pred_obj, gold_obj)
    r_kv = compute_kv_f1(pred_obj, gold_obj)
    composite = w1 * r_format + w2 * r_path + w3 * r_kv
    return composite, {"r_format": r_format, "r_path": r_path, "r_kv": r_kv}


def _log_composite_metrics(
    sub_rewards: list[dict[str, float]] | deque, prefix: str
) -> None:
    """Log sub-reward means to W&B (commit=False, synced to the trainer step).

    ``composite/batch/*`` is the current call's mean; ``composite/step/*`` is the
    smoothed sliding-window mean (the main signal).
    """
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    n = len(sub_rewards)
    if n == 0:
        return
    parse_fails = sum(1 for s in sub_rewards if s["r_format"] == 0.0)
    wandb.log(
        {
            f"{prefix}/r_format_mean": sum(s["r_format"] for s in sub_rewards) / n,
            f"{prefix}/r_path_mean": sum(s["r_path"] for s in sub_rewards) / n,
            f"{prefix}/r_kv_mean": sum(s["r_kv"] for s in sub_rewards) / n,
            f"{prefix}/parse_fail_rate": parse_fails / n,
        },
        commit=False,
    )


try:
    from swift.rewards import AsyncORM, orms  # ty: ignore[unresolved-import]  # ms-swift, GPU-only

    class JsonKvF1Reward(AsyncORM):
        """DEPTH reward exposed to ms-swift via ``--reward_funcs json_kv_f1``.

        Scores ``R_kv`` by default; ``REWARD_W1`` / ``REWARD_W2`` enable the
        Appendix A ablation sub-rewards ``R_format`` / ``R_path``.
        """

        def __init__(self, args=None) -> None:
            """Normalize the three reward weights once per trainer."""
            if getattr(args, "vllm_server_pass_dataset", False) or getattr(
                args, "multi_turn_scheduler", None
            ):
                raise ValueError(
                    "DEPTH requires single-turn rollout with vllm_server_pass_dataset=False "
                    "to keep solution on the trainer."
                )
            w1 = float(os.getenv("REWARD_W1", str(DEFAULT_W1)))
            w2 = float(os.getenv("REWARD_W2", str(DEFAULT_W2)))
            w3 = float(os.getenv("REWARD_W3", str(DEFAULT_W3)))
            w_sum = w1 + w2 + w3
            if w_sum <= 0:
                logger.warning("Weight sum <= 0; using defaults")
                self.w1, self.w2, self.w3 = DEFAULT_W1, DEFAULT_W2, DEFAULT_W3
            else:
                self.w1, self.w2, self.w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum
                if abs(w_sum - 1.0) > 1e-6:
                    logger.warning(
                        f"Weights summed to {w_sum:.4f}; normalised to "
                        f"({self.w1:.4f}, {self.w2:.4f}, {self.w3:.4f})"
                    )

            self._step_window: deque[dict[str, float]] = deque(
                maxlen=DEFAULT_WINDOW_SIZE
            )
            logger.info("JsonKvF1Reward weights: %s", (self.w1, self.w2, self.w3))

        async def __call__(
            self,
            completions: list[str],
            solution: list[str] | None = None,
            **kwargs,
        ) -> list[float]:
            """Use the aligned solution batch supplied by ms-swift after rollout."""
            if not completions:
                return []
            if not (self.w2 or self.w3):
                solution = [""] * len(completions)
            elif not isinstance(solution, list) or len(solution) != len(completions):
                raise ValueError(
                    "Expected one solution per completion. Reconvert the training split "
                    "with depth.data.download --convert."
                )

            scores: list[float] = []
            sub_rewards: list[dict[str, float]] = []
            for i, (completion, target) in enumerate(
                zip(completions, solution, strict=True)
            ):
                if not isinstance(target, str):
                    raise ValueError(
                        f"Expected a JSON string in solution at batch index {i}"
                    )
                try:
                    reward, sub = compute_composite_reward(
                        completion, target, self.w1, self.w2, self.w3
                    )
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"Invalid solution at batch index {i}") from exc
                scores.append(reward)
                sub_rewards.append(sub)

            _log_composite_metrics(sub_rewards, prefix="composite/batch")
            self._step_window.extend(sub_rewards)
            _log_composite_metrics(list(self._step_window), prefix="composite/step")
            return scores

    orms["json_kv_f1"] = JsonKvF1Reward

except ImportError:
    logger.debug("swift.rewards not available; JsonKvF1Reward not registered")
