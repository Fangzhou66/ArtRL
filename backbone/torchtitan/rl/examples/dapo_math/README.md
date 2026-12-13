# DAPO Math on TorchTitan + ArtRL

Single-turn verifiable math RL built on TorchTitan + vLLM, using [DAPO-Math-17k](https://huggingface.co/datasets/hamishivi/DAPO-Math-17k-Processed_filtered) for training, [AIME 2025](https://huggingface.co/datasets/opencompass/AIME2025) for validation, and [Math-Verify](https://github.com/huggingface/Math-Verify) for answer checking, with optional `ArtRL` task-pool hooks (`ART_RL_ROOT`).

## Environment

```text
user math problem -> one assistant solution -> binary Math-Verify reward
```

- **Training dataset:** `hamishivi/DAPO-Math-17k-Processed_filtered` (12,643 verifiable prompts in `Answer:` format).
- **Validation dataset:** All 30 problems from `opencompass/AIME2025` (`AIME2025-I` + `AIME2025-II`).
- **ArtRL hook (optional):** When `ART_RL_ROOT` is set, `DapoMathDataset` initializes and hot-reloads `data/mix/live.jsonl`, while `DapoMathRollouter.score_group` writes rollout traces and `harder` / `easier` signals on zero-variance training groups (leaving negative validation `group_id`s untouched).

## Setup

Install the TorchTitan RL stack (`uv sync --project tmax/runbook` or your cluster environment), install `math-verify`, and place the repository and vendored TorchTitan core on `PYTHONPATH`:

```bash
uv pip install -r backbone/torchtitan/rl/examples/dapo_math/requirements.txt
export PYTHONPATH="$PWD:$PWD/backbone/torchtitan/core:${PYTHONPATH:-}"
```

## Configurations

| Config | Model | Topology | Context (`prompt + response`) | Purpose |
| --- | --- | --- | --- | --- |
| `rl_dapo_qwen3_0_6b_math_artrl_smoke` | `Qwen/Qwen3-0.6B` | 2 GPUs (1 train TP=1 + 1 gen TP=1) | `1024 + 2048` (`3072`) | Quick 4-step end-to-end smoke with `ArtRL` signals |
| `rl_dapo_qwen3_4b_math_8k` | `Qwen/Qwen3-4B-Base` | 8 GPUs (1 train TP=2 + 6 gen TP=1) | `2048 + 8192` (`10240`) | 150-step 8K DAPO-Math recipe |
| `rl_dapo_qwen3_4b_math_32k` | `Qwen/Qwen3-4B-Base` | 8 GPUs (1 train TP=2 + 6 gen TP=1) | `2048 + 32768` (`34816`) | 150-step 32K DAPO-Math recipe |

## Run the 2-GPU Qwen3-0.6B Smoke Test

Point `--hf_assets_path` at your local `Qwen3-0.6B` weights and optionally set `ART_RL_ROOT` to emit `ArtRL` signals and enable live mix reloads (an asynchronous math task author such as `examples.math_tinker_free.author` can run against the same root):

```bash
export ART_RL_ROOT=./exp/dapo-math-smoke
export DAPO_MAX_SAMPLES=64

python -m backbone.torchtitan.rl.train \
  --module backbone.torchtitan.rl.examples.dapo_math \
  --config rl_dapo_qwen3_0_6b_math_artrl_smoke \
  --hf_assets_path /abs/path/to/Qwen3-0.6B \
  --dump_folder outputs/rl/qwen3_0_6b_dapo_math_smoke
```

Override GPU layout on a shared box via environment variables when needed: `DAPO_TRAIN_TP`, `DAPO_GEN_TP`, `DAPO_NUM_GENERATORS`, and `DAPO_GPU_MEM_LIMIT`.

## Run the 8-GPU Qwen3-4B Reference Recipe

```bash
python -m backbone.torchtitan.rl.train \
  --module backbone.torchtitan.rl.examples.dapo_math \
  --config rl_dapo_qwen3_4b_math_8k \
  --hf_assets_path /abs/path/to/Qwen3-4B-Base \
  --dump_folder outputs/rl/qwen3_4b_dapo_math_8k_150
```

Use `--config rl_dapo_qwen3_4b_math_32k` for the 32K variant, and pass `--metrics.no-enable-wandb` if W&B is not configured.
