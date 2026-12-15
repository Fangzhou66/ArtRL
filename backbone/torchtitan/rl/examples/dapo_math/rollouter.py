# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backbone.torchtitan.rl.environment import TokenEnv
from backbone.torchtitan.rl.examples.dapo_math.data import (
    AIME2025Dataset,
    DapoMathDataset,
    DapoMathSample,
)
from backbone.torchtitan.rl.examples.dapo_math.env import DapoMathEnv
from backbone.torchtitan.rl.examples.dapo_math.rubric import RewardMathVerify
from backbone.torchtitan.rl.rollout.advantage import AdvantageEstimator
from backbone.torchtitan.rl.rollout.rollouter import Rollouter
from backbone.torchtitan.rl.rollout.types import Rollout
from backbone.torchtitan.rl.rubrics import Rubric, RubricOutput

logger = logging.getLogger(__name__)


def _format_trace(rollout: Rollout) -> list[dict[str, object]]:
    """Serialize rollout assistant turns into ``ArtRL.report`` trace entries."""
    turns: list[dict[str, object]] = []
    for idx, turn in enumerate(rollout.turns, start=1):
        content = ""
        if isinstance(turn.completion_message, dict):
            content = str(turn.completion_message.get("content") or "")
        turns.append(
            {
                "turn": idx,
                "raw": content,
                "output": content,
            }
        )
    return turns


class DapoMathRollouter(Rollouter):
    """Single-turn math reasoning with Math-Verify reward and optional ``ArtRL`` reporting."""

    @dataclass(kw_only=True, slots=True)
    class Config(Rollouter.Config):
        train_dataset: DapoMathDataset.Config = field(
            default_factory=DapoMathDataset.Config
        )
        validation_dataset: AIME2025Dataset.Config = field(
            default_factory=AIME2025Dataset.Config
        )
        rubric: Rubric.Config = field(
            default_factory=lambda: Rubric.Config(
                reward_fns=[RewardMathVerify.Config(weight=1.0)],
                error_reward=0.0,
            )
        )
        message_env: DapoMathEnv.Config = field(default_factory=DapoMathEnv.Config)
        token_env: TokenEnv.Config = field(
            default_factory=lambda: TokenEnv.Config(
                max_rollout_tokens=10240,
                max_num_turns=1,
            )
        )
        advantage: AdvantageEstimator.Config = field(
            default_factory=lambda: AdvantageEstimator.Config(
                should_std_normalize=False
            )
        )

    async def score_group(
        self,
        rollouts: list[Rollout],
        env_input: object,
    ) -> list[RubricOutput]:
        """Score a group and emit ``ArtRL`` signals on zero-variance training groups.

        Args:
            rollouts: Sibling rollouts generated for ``env_input``.
            env_input: Prompt sample shared across the group.

        Returns:
            Scored ``RubricOutput`` list aligned with ``rollouts``.
        """
        outputs = await super().score_group(rollouts, env_input)
        pool = getattr(self._train_dataset, "art_rl_pool", None)
        if (
            pool is not None
            and isinstance(env_input, DapoMathSample)
            and env_input.task_id
            and rollouts
            and rollouts[0].group_id >= 0
        ):
            try:
                task_ref = (
                    env_input.task_id
                    if env_input.rev == 0
                    else {
                        "task_id": env_input.task_id,
                        "metadata": {"rev": env_input.rev},
                    }
                )
                pool.report(
                    task_ref,
                    rewards=[float(o.reward) for o in outputs],
                    traces=[_format_trace(r) for r in rollouts],
                    group=rollouts[0].group_id,
                    agent="dapo_math",
                )
            except Exception as exc:  # noqa: BLE001 -- signal write must not abort RL step
                logger.warning(
                    "DapoMathRollouter: failed to report task %s group %d to ArtRL (%s)",
                    env_input.task_id,
                    rollouts[0].group_id,
                    exc,
                )
        return outputs
