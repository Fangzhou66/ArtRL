# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from art_rl import ArtRL

from datasets import concatenate_datasets, load_dataset
from torchtitan.config import Configurable

logger = logging.getLogger(__name__)

_AIME_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n"
    "{problem}\n\n"
    'Remember to put your answer on its own line after "Answer:".'
)


@dataclass(frozen=True, kw_only=True, slots=True)
class DapoMathSample:
    """A math prompt paired with its expected final answer and optional ArtRL id."""

    prompt: str
    ground_truth: str
    task_id: str = ""
    rev: int = 0


def _sample_from_artrl_row(row: Mapping[str, Any]) -> DapoMathSample:
    """Convert an ArtRL task pool row into a ``DapoMathSample``."""
    prompt_raw = row.get("prompt")
    if prompt_raw is None:
        source_prompt = row.get("source_prompt")
        if (
            isinstance(source_prompt, list)
            and len(source_prompt) == 1
            and isinstance(source_prompt[0], Mapping)
        ):
            prompt_raw = source_prompt[0].get("content")
    if not isinstance(prompt_raw, str) or not prompt_raw.strip():
        raise ValueError(f"ArtRL math row is missing a prompt string: {row!r}")
    gt = row.get("ground_truth")
    if gt is None:
        gt = row.get("answer")
    if gt is None:
        raise ValueError(f"ArtRL math row is missing ground_truth/answer: {row!r}")
    task_id = str(row.get("label") or row.get("task_id") or row.get("id") or "")
    md = row.get("metadata")
    rev = int(md["rev"]) if isinstance(md, Mapping) and md.get("rev") is not None else 0
    return DapoMathSample(
        prompt=prompt_raw,
        ground_truth=str(gt),
        task_id=task_id,
        rev=rev,
    )


def _load_dapo_rows(repo_id: str, split: str, max_samples: int) -> list[dict[str, Any]]:
    dataset = load_dataset(repo_id, split=split)
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(dataset):
        prompt_messages = row["source_prompt"]
        if len(prompt_messages) != 1 or prompt_messages[0]["role"] != "user":
            raise ValueError("DAPO-Math rows must contain exactly one user prompt")
        task_id = f"dapo-{idx:05d}"
        rows.append(
            {
                "task_id": task_id,
                "label": task_id,
                "prompt": prompt_messages[0]["content"],
                "ground_truth": str(row["ground_truth"]),
                "metadata": {"rev": 0, "source": repo_id, "split": split},
            }
        )
    return rows


# TODO: Share this cycling iterator with other RL datasets instead of keeping
# per-environment implementations.
class _CyclingDataset(Configurable):
    """Provides an endless, resumable stream over a finite sample list."""

    def __init__(
        self,
        samples: list[DapoMathSample],
        *,
        seed: int,
        shuffle: bool,
    ) -> None:
        if not samples:
            raise ValueError("math dataset must contain at least one sample")
        self._samples = samples
        self._rng = random.Random(seed)
        self._shuffle = shuffle
        self._order = list(range(len(samples)))
        if shuffle:
            self._rng.shuffle(self._order)
        self._position = 0

    def __iter__(self) -> Iterator[DapoMathSample]:
        return self

    def __next__(self) -> DapoMathSample:
        if self._position == len(self._order):
            # Rollout production consumes an endless stream; crossing the dataset
            # boundary starts a new epoch. Training reshuffles; validation does not.
            if self._shuffle:
                self._rng.shuffle(self._order)
            self._position = 0
        sample_index = self._order[self._position]
        self._position += 1
        return self._samples[sample_index]

    def state_dict(self) -> dict:
        """Snapshot row order and position so resume continues the same stream.

        Returns:
            Serialized RNG state, index order, and cursor position.
        """
        return {
            "rng_state": self._rng.getstate(),
            "order": list(self._order),
            "position": self._position,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore state returned by `state_dict`."""
        self._rng.setstate(state_dict["rng_state"])
        self._order = list(state_dict["order"])
        self._position = state_dict["position"]


class DapoMathDataset(_CyclingDataset):
    """Provides filtered DAPO-Math problems, optionally backed by an ``ArtRL`` pool."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        repo_id: str = "hamishivi/DAPO-Math-17k-Processed_filtered"
        split: str = "train"
        seed: int = 42
        shuffle: bool = True
        max_samples: int = 0
        art_rl_root: str = field(
            default_factory=lambda: os.environ.get("ART_RL_ROOT", "")
        )
        art_rl_run: str = field(
            default_factory=lambda: os.environ.get("ART_RL_RUN", "")
        )
        harder_ratio: float = 1.0
        easier_ratio: float = 0.0
        reload_interval_sec: float = 5.0

    def __init__(self, config: Config) -> None:
        self._config = config
        self._art_rl_pool: ArtRL | None = None
        self._reload_lock = threading.Lock()
        self._last_reload_check = time.monotonic()
        self._lineage_events: list[dict[str, Any]] = []

        root_str = config.art_rl_root.strip()
        if root_str:
            root_path = Path(root_str)
            experiment_json = root_path / "experiment.json"
            seed_rows = (
                None
                if experiment_json.is_file()
                else _load_dapo_rows(config.repo_id, config.split, config.max_samples)
            )
            pool = ArtRL.open(
                root_path,
                seed_tasks=seed_rows,
                run=config.art_rl_run.strip() or None,
                purpose="dapo_math",
                harder_ratio=config.harder_ratio,
                easier_ratio=config.easier_ratio,
                seed=config.seed,
            )
            self._art_rl_pool = pool
            samples = [_sample_from_artrl_row(row) for row in pool.tasks]
            if config.max_samples > 0 and experiment_json.is_file():
                samples = samples[: config.max_samples]
            self._mix_version = pool.mix_version or 1
        else:
            raw_rows = _load_dapo_rows(config.repo_id, config.split, config.max_samples)
            samples = [_sample_from_artrl_row(row) for row in raw_rows]
            self._mix_version = None

        super().__init__(samples, seed=config.seed, shuffle=config.shuffle)

    @property
    def art_rl_pool(self) -> ArtRL | None:
        """Return the active ``ArtRL`` pool when ``art_rl_root`` is configured."""
        return self._art_rl_pool

    def __next__(self) -> DapoMathSample:
        self._maybe_reload()
        return super().__next__()

    def drain_lineage_events(self) -> list[dict[str, Any]]:
        """Return pending hot-reload events consumed by the RL controller.

        Returns:
            Recorded ``hot_reload`` event dicts since the previous drain call.
        """
        with self._reload_lock:
            events = list(self._lineage_events)
            self._lineage_events.clear()
            return events

    def _maybe_reload(self, *, force: bool = False) -> bool:
        pool = self._art_rl_pool
        if pool is None:
            return False
        now = time.monotonic()
        if (
            not force
            and (now - self._last_reload_check) < self._config.reload_interval_sec
        ):
            return False
        with self._reload_lock:
            self._last_reload_check = now
            if not pool.reload():
                return False
            fresh = [_sample_from_artrl_row(row) for row in pool.tasks]
            if self._config.max_samples > 0:
                fresh = fresh[: self._config.max_samples]
            if not fresh:
                logger.warning(
                    "DapoMathDataset: reloaded mix has no rows; keeping current pool"
                )
                return False
            prev_version = self._mix_version
            self._samples = fresh
            self._order = list(range(len(fresh)))
            if self._shuffle:
                self._rng.shuffle(self._order)
            self._position = 0
            self._mix_version = pool.mix_version
            self._lineage_events.append(
                {
                    "event": "hot_reload",
                    "prev_mix_version": prev_version,
                    "mix_version": self._mix_version,
                    "num_tasks": len(fresh),
                }
            )
            logger.info(
                "DapoMathDataset: reloaded ArtRL mix v%s (%d tasks)",
                self._mix_version,
                len(fresh),
            )
            return True


class AIME2025Dataset(_CyclingDataset):
    """Provides AIME 2025 I+II problems using the DAPO answer format."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        repo_id: str = "opencompass/AIME2025"
        subsets: tuple[str, ...] = ("AIME2025-I", "AIME2025-II")
        split: str = "test"
        seed: int = 99
        shuffle: bool = False
        num_samples: int = 30

    def __init__(self, config: Config) -> None:
        dataset = concatenate_datasets(
            [
                load_dataset(config.repo_id, subset, split=config.split)
                for subset in config.subsets
            ]
        ).select(range(config.num_samples))
        samples = [
            DapoMathSample(
                prompt=_AIME_PROMPT_TEMPLATE.format(problem=row["question"]),
                ground_truth=str(row["answer"]),
            )
            for row in dataset
        ]
        super().__init__(samples, seed=config.seed, shuffle=config.shuffle)
