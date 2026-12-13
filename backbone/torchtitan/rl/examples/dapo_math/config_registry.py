# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-node DAPO-Math recipes for ``ArtRL`` TorchTitan RL."""

from __future__ import annotations

import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.models.qwen3 import model_registry
from torchtitan.protocols.model_spec import ModelSpec

from backbone.torchtitan.rl.actors.generator import (
    SamplingConfig,
    VLLMCudagraphConfig,
    VLLMGenerator,
)
from backbone.torchtitan.rl.actors.trainer import PolicyTrainer
from backbone.torchtitan.rl.components.batcher import BatchConfig, Batcher
from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from backbone.torchtitan.rl.environment import TokenEnv
from backbone.torchtitan.rl.examples.dapo_math.data import (
    AIME2025Dataset,
    DapoMathDataset,
)
from backbone.torchtitan.rl.examples.dapo_math.rollouter import DapoMathRollouter
from backbone.torchtitan.rl.losses import DAPOLoss
from backbone.torchtitan.rl.models.cast_linear import LMHeadCastConverter
from backbone.torchtitan.rl.models.vllm_registry import InferenceParallelismConfig
from backbone.torchtitan.rl.observability.metrics import MetricsProcessor
from backbone.torchtitan.rl.renderer import RendererConfig
from backbone.torchtitan.rl.routing.inter_generator_router import InterGeneratorRouter
from backbone.torchtitan.rl.routing.strategies import LeastLoadedRoutingStrategy


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _set_max_seq_len(model_spec: ModelSpec, max_seq_len: int) -> None:
    """Set every layer's RoPE ``max_seq_len`` so long math rollouts fit."""
    for layer in model_spec.model.layers:
        rope = getattr(getattr(layer, "attention", None), "rope", None)
        if rope is not None:
            rope.max_seq_len = max_seq_len


def _qwen3_4b_dapo_math_config(
    *,
    max_response_tokens: int,
    max_total_tokens: int,
    dump_folder: str,
) -> Controller.Config:
    """Build the shared Qwen3-4B DAPO-Math configuration."""
    num_validation_samples = 30
    model_spec = model_registry(
        "4B",
        attn_backend="varlen",
        # Compute vocabulary logits in fp32; the rest of the forward uses bf16.
        converters=[LMHeadCastConverter.Config()],
    )
    _set_max_seq_len(model_spec, max_total_tokens)
    validation_dataset = AIME2025Dataset.Config(
        num_samples=num_validation_samples,
    )
    return Controller.Config(
        model_spec=model_spec,
        hf_assets_path="backbone/torchtitan/rl/example_checkpoint/Qwen3-4B-Base",
        dump_folder=dump_folder,
        async_loop=AsyncLoopConfig(
            num_training_steps=150,
            num_groups_per_train_step=8,
            group_size=16,
            max_offpolicy_steps=4,
            validation=ValidationConfig(
                num_samples=num_validation_samples,
            ),
            batcher=Batcher.Config(
                batch=BatchConfig(local_batch_size=1, seq_len=max_total_tokens),
            ),
        ),
        compile=CompileConfig(enable=True, backend="aot_eager"),
        rollouter=DapoMathRollouter.Config(
            validation_dataset=validation_dataset,
            token_env=TokenEnv.Config(
                max_rollout_tokens=max_total_tokens,
                max_num_turns=1,
            ),
        ),
        renderer=RendererConfig(name="qwen3", enable_thinking=True),
        num_generators=6,
        generator_router=InterGeneratorRouter.Config(
            strategy=LeastLoadedRoutingStrategy.Config()
        ),
        metrics=MetricsProcessor.Config(
            enable_wandb=True,
            console_log_keys_validation=[
                "validation_reward/_mean",
                "validation_reward/_max",
                "validation/response_length/mean",
                "timing/validate",
            ],
        ),
        trainer=PolicyTrainer.Config(
            optimizer=default_adamw(
                lr=1e-6,
                betas=(0.9, 0.98),
                weight_decay=0.1,
            ),
            # A minimum factor of 1 keeps the learning rate constant.
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=0,
                min_lr_factor=1.0,
            ),
            training=TrainingConfig(),
            parallelism=ParallelismConfig(
                data_parallel_replicate_degree=1,
                data_parallel_shard_degree=1,
                tensor_parallel_degree=2,
            ),
            checkpoint=CheckpointManager.Config(
                enable=True,
                initial_load_in_hf=True,
                interval=100,
                last_save_model_only=False,
                keep_latest_k=3,
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=DAPOLoss.Config(
                    ratio_clip_low=0.2,
                    ratio_clip_high=0.28,
                ),
            ),
        ),
        generator=VLLMGenerator.Config(
            model_dtype="bfloat16",
            gpu_memory_limit=_env_float("DAPO_GPU_MEM_LIMIT", 0.9),
            parallelism=InferenceParallelismConfig(
                data_parallel_degree=1,
                tensor_parallel_degree=1,
            ),
            cudagraph=VLLMCudagraphConfig(enable=True),
            checkpoint=CheckpointManager.Config(enable=False),
            sampling=SamplingConfig(
                temperature=1.0,
                top_p=1.0,
                max_tokens=max_response_tokens,
            ),
        ),
    )


def rl_dapo_qwen3_4b_math_8k() -> Controller.Config:
    """Run 8K responses on one node: one TP=2 trainer and six TP=1 generators.

    Returns:
        Controller configuration for 8K DAPO-Math on Qwen3-4B.
    """
    return _qwen3_4b_dapo_math_config(
        max_response_tokens=8192,
        max_total_tokens=10240,
        dump_folder="outputs/rl/qwen3_4b_dapo_math_8k",
    )


def rl_dapo_qwen3_4b_math_32k() -> Controller.Config:
    """Run 32K responses on one node: one TP=2 trainer and six TP=1 generators.

    Returns:
        Controller configuration for 32K DAPO-Math on Qwen3-4B.
    """
    return _qwen3_4b_dapo_math_config(
        max_response_tokens=32768,
        max_total_tokens=34816,
        dump_folder="outputs/rl/qwen3_4b_dapo_math_32k",
    )


def rl_dapo_qwen3_0_6b_math_artrl_smoke() -> Controller.Config:
    """2-GPU smoke config for Qwen3-0.6B on DAPO-Math + AIME2025 + ArtRL signals.

    Defaults to 1 trainer GPU (TP=1) + 1 generator GPU (TP=1) so it fits cleanly
    on a 2-GPU slice, while writing rollout records and ``harder``/``easier`` signals
    when ``ART_RL_ROOT`` is set in the environment.

    Returns:
        Controller configuration for the Qwen3-0.6B ArtRL DAPO-Math smoke run.
    """
    max_response_tokens = 2048
    max_total_tokens = 3072
    num_validation_samples = 4
    model_spec = model_registry(
        "0.6B",
        attn_backend="varlen",
        converters=[LMHeadCastConverter.Config()],
    )
    _set_max_seq_len(model_spec, max_total_tokens)
    return Controller.Config(
        model_spec=model_spec,
        hf_assets_path="backbone/torchtitan/rl/example_checkpoint/Qwen3-0.6B",
        dump_folder="outputs/rl/qwen3_0_6b_dapo_math_artrl_smoke",
        async_loop=AsyncLoopConfig(
            num_training_steps=4,
            num_groups_per_train_step=4,
            group_size=4,
            max_offpolicy_steps=1,
            validation=ValidationConfig(
                num_samples=num_validation_samples,
                interval=4,
            ),
            batcher=Batcher.Config(
                batch=BatchConfig(local_batch_size=1, seq_len=max_total_tokens),
            ),
            training_sample_builder=TrainingSampleBuilder.Config(
                # Keep smoke steps moving even if all 4 groups in a tiny 0.6B batch
                # score uniformly, while DapoMathRollouter still emits ArtRL signals.
                drop_zero_std_reward_groups=False,
            ),
        ),
        compile=CompileConfig(enable=True, backend="aot_eager"),
        rollouter=DapoMathRollouter.Config(
            train_dataset=DapoMathDataset.Config(
                max_samples=_env_int("DAPO_MAX_SAMPLES", 64),
                reload_interval_sec=1.0,
            ),
            validation_dataset=AIME2025Dataset.Config(
                num_samples=num_validation_samples,
            ),
            token_env=TokenEnv.Config(
                max_rollout_tokens=max_total_tokens,
                max_num_turns=1,
            ),
        ),
        renderer=RendererConfig(name="qwen3", enable_thinking=True),
        num_generators=_env_int("DAPO_NUM_GENERATORS", 1),
        generator_router=InterGeneratorRouter.Config(
            strategy=LeastLoadedRoutingStrategy.Config()
        ),
        metrics=MetricsProcessor.Config(
            enable_wandb=False,
            console_log_keys_validation=[
                "validation_reward/_mean",
                "validation_reward/_max",
                "validation/response_length/mean",
                "timing/validate",
            ],
        ),
        trainer=PolicyTrainer.Config(
            optimizer=default_adamw(
                lr=1e-6,
                betas=(0.9, 0.98),
                weight_decay=0.1,
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=0,
                min_lr_factor=1.0,
            ),
            training=TrainingConfig(),
            parallelism=ParallelismConfig(
                data_parallel_replicate_degree=1,
                data_parallel_shard_degree=1,
                tensor_parallel_degree=_env_int("DAPO_TRAIN_TP", 1),
            ),
            checkpoint=CheckpointManager.Config(
                enable=False,
                initial_load_in_hf=True,
                last_save_model_only=False,
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=DAPOLoss.Config(
                    ratio_clip_low=0.2,
                    ratio_clip_high=0.28,
                ),
            ),
        ),
        generator=VLLMGenerator.Config(
            model_dtype="bfloat16",
            gpu_memory_limit=_env_float("DAPO_GPU_MEM_LIMIT", 0.55),
            kv_cache_gb=_env_float("DAPO_KV_CACHE_GB", 8.0),
            parallelism=InferenceParallelismConfig(
                data_parallel_degree=1,
                tensor_parallel_degree=_env_int("DAPO_GEN_TP", 1),
            ),
            cudagraph=VLLMCudagraphConfig(enable=True, mode="FULL_DECODE_ONLY"),
            checkpoint=CheckpointManager.Config(enable=False),
            sampling=SamplingConfig(
                temperature=1.0,
                top_p=1.0,
                max_tokens=max_response_tokens,
            ),
        ),
    )
