# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for ``backbone.torchtitan.rl.examples.dapo_math``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from backbone.torchtitan.rl.examples.dapo_math import (
    config_registry,
    DapoMathDataset,
    DapoMathEnv,
    DapoMathRollouter,
    DapoMathSample,
    data as dapo_data,
    RewardMathVerify,
    score_math_response,
)
from backbone.torchtitan.rl.rollout import Rollout, RolloutStatus, RolloutTurn
from backbone.torchtitan.rl.types import RolloutTurnID
from tmax import layout


class _FakeHFDataset:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = list(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def select(self, indices):
        return _FakeHFDataset([self._rows[i] for i in indices])


_FAKE_DAPO_ROWS = [
    {
        "source_prompt": [{"role": "user", "content": f"Compute {i} + {i}."}],
        "ground_truth": str(2 * i),
    }
    for i in range(1, 5)
]


def _assistant_rollout(content: str, *, group_id: int, rollout_id: int) -> Rollout:
    return Rollout(
        group_id=group_id,
        rollout_id=rollout_id,
        status=RolloutStatus.COMPLETED,
        turns=[
            RolloutTurn(
                rollout_id=RolloutTurnID(
                    group_id=group_id, rollout_id=rollout_id, turn_id=0
                ),
                prompt_token_ids=[],
                completion_token_ids=[],
                completion_logprobs=[],
                min_policy_version=0,
                completion_message={"role": "assistant", "content": content},
            )
        ],
    )


def test_dapo_dataset_static_cycling_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dapo_data, "load_dataset", lambda *a, **k: _FakeHFDataset(_FAKE_DAPO_ROWS)
    )
    cfg = DapoMathDataset.Config(seed=7, max_samples=3, art_rl_root="")
    ds = DapoMathDataset(cfg)
    assert ds.art_rl_pool is None

    first = next(ds)
    ckpt = ds.state_dict()
    expected = [next(ds), next(ds), next(ds)]

    resumed = DapoMathDataset(cfg)
    resumed.load_state_dict(ckpt)
    assert [next(resumed), next(resumed), next(resumed)] == expected
    assert isinstance(first, DapoMathSample)


def test_dapo_dataset_artrl_seed_and_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dapo_data, "load_dataset", lambda *a, **k: _FakeHFDataset(_FAKE_DAPO_ROWS)
    )
    exp_root = tmp_path / "exp-dapo"
    ds = DapoMathDataset(
        DapoMathDataset.Config(
            seed=3,
            max_samples=2,
            art_rl_root=str(exp_root),
            art_rl_run="dapo-run-1",
            reload_interval_sec=0.0,
        )
    )
    assert ds.art_rl_pool is not None
    assert ds.art_rl_pool.mix_version == 1
    assert (exp_root / "experiment.json").is_file()

    # Publish a harder rewrite row as mix v2 and verify next(ds) picks it up.
    lr = layout.Root(exp_root)
    new_row = {
        "task_id": "dapo-00000",
        "label": "dapo-00000",
        "prompt": "Compute 100 + 200.",
        "ground_truth": "300",
        "metadata": {"rev": 1},
    }
    unchanged = json.loads(lr.mix.live.read_text(encoding="utf-8").splitlines()[1])
    lr.mix.publish([json.dumps(new_row), json.dumps(unchanged)])

    seen_prompts = {next(ds).prompt, next(ds).prompt, next(ds).prompt}
    assert "Compute 100 + 200." in seen_prompts
    events = ds.drain_lineage_events()
    assert len(events) == 1
    assert events[0]["event"] == "hot_reload"
    assert events[0]["mix_version"] == 2


def test_dapo_env_and_reward() -> None:
    sample = DapoMathSample(prompt="What is 17 + 17?", ground_truth="34")
    env = DapoMathEnv(DapoMathEnv.Config(), env_input=sample)
    init_out = asyncio.run(env.init())
    assert init_out.init_prompt_messages == [
        {"role": "user", "content": "What is 17 + 17?"}
    ]
    step_out = asyncio.run(env.step({"role": "assistant", "content": "\\boxed{34}"}))
    assert step_out.done is True

    assert score_math_response("Step by step.\nAnswer: $34$", "34") == 1.0
    assert score_math_response("Final result: \\boxed{34}", "34") == 1.0
    assert score_math_response("Answer: $35$", "34") == 0.0

    reward_fn = RewardMathVerify(RewardMathVerify.Config())
    good = _assistant_rollout("Answer: $34$", group_id=1, rollout_id=0)
    bad = _assistant_rollout("Answer: $99$", group_id=1, rollout_id=1)
    assert asyncio.run(reward_fn(good, sample)) == 1.0
    assert asyncio.run(reward_fn(bad, sample)) == 0.0


def test_rollouter_reports_zero_variance_train_groups_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dapo_data, "load_dataset", lambda *a, **k: _FakeHFDataset(_FAKE_DAPO_ROWS)
    )
    exp_root = tmp_path / "exp-rollouter"
    cfg = DapoMathRollouter.Config(
        train_dataset=DapoMathDataset.Config(
            max_samples=2,
            art_rl_root=str(exp_root),
            art_rl_run="dapo-run-1",
            reload_interval_sec=0.0,
        ),
        validation_dataset=dapo_data.AIME2025Dataset.Config(num_samples=1),
    )
    # Provide an offline AIME dataset without network access.
    monkeypatch.setattr(
        dapo_data,
        "concatenate_datasets",
        lambda parts: _FakeHFDataset([{"question": "Find 1+1.", "answer": "2"}]),
    )
    rollouter = cfg.build()
    sample = DapoMathSample(
        prompt="Compute 1 + 1.",
        ground_truth="2",
        task_id="dapo-00000",
        rev=0,
    )

    # Validation groups (negative group_id) never emit signals.
    asyncio.run(
        rollouter.score_group(
            [
                _assistant_rollout("\\boxed{2}", group_id=-1, rollout_id=0),
                _assistant_rollout("\\boxed{2}", group_id=-1, rollout_id=1),
            ],
            sample,
        )
    )
    pool = rollouter._train_dataset.art_rl_pool
    assert pool is not None
    assert pool.status()["pending_signals"] == 0

    # Mixed training group -> no signal.
    asyncio.run(
        rollouter.score_group(
            [
                _assistant_rollout("\\boxed{2}", group_id=1, rollout_id=0),
                _assistant_rollout("\\boxed{9}", group_id=1, rollout_id=1),
            ],
            sample,
        )
    )
    assert pool.status()["pending_signals"] == 0

    # All-pass training group -> emits 'harder' signal + rollout records.
    asyncio.run(
        rollouter.score_group(
            [
                _assistant_rollout("\\boxed{2}", group_id=2, rollout_id=0),
                _assistant_rollout("Answer: $2$", group_id=2, rollout_id=1),
            ],
            sample,
        )
    )
    sig_files = pool.run.signal_files()
    assert len(sig_files) == 1
    sig = json.loads(sig_files[0].read_text(encoding="utf-8"))
    assert sig["task"] == "dapo-00000"
    assert sig["direction"] == "harder"
    assert len(sig["attempts"]) == 2


def test_config_registry_builds_configs() -> None:
    cfg_smoke = config_registry.rl_dapo_qwen3_0_6b_math_artrl_smoke()
    cfg_8k = config_registry.rl_dapo_qwen3_4b_math_8k()
    cfg_32k = config_registry.rl_dapo_qwen3_4b_math_32k()
    assert cfg_smoke.async_loop.num_training_steps == 4
    assert cfg_smoke.num_generators == 1
    assert cfg_8k.async_loop.batcher.batch.seq_len == 10240
    assert cfg_32k.async_loop.batcher.batch.seq_len == 34816
