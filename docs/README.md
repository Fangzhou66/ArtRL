# ArtRL Documentation Hub

Central index of guides, contracts, dataset pipelines, and runbooks across the `art-rl` repository.

> **New here?** Start with the [Quick Start](../README.md#quick-start) (`uv pip install -e ".[all]"` and `art-rl test smoke`, plus the 4-line `ArtRL` SDK and offline replay).

---

## Getting Started

| Document | What it covers |
| --- | --- |
| [`README.md`](../README.md) | Overview, Terminal-Bench 2.1 results, architecture figure, `.[all]` install, 4-line `ArtRL` SDK, `art-rl` CLI, and runnable examples |
| [`tmax/EVOLVE_QUICKSTART.md`](../tmax/EVOLVE_QUICKSTART.md) | End-to-end walkthrough of training alongside the asynchronous Improver loop over one `$TRL_BASE` root |
| [`tmax/runbook/REPRO_9B.md`](../tmax/runbook/REPRO_9B.md) | Reproducing the 9B ArtRL paper run (`repro_9b.sh`) and multi-node Slurm/Monarch TCP launch (`launch_slurm.sh`) |
| [`tmax/runbook/REPRO_MOE.md`](../tmax/runbook/REPRO_MOE.md) | Paper recipes and reference TB-2.1 curves for Qwen3.5-35B-A3B and Qwen3.5-122B-A10B ArtRL runs |
| [`tmax/STANDALONE_9B.md`](../tmax/STANDALONE_9B.md) | Standalone 9B open-source entry point (`art-rl train` / `backbone.torchtitan.rl.train`) with nothing pre-provisioned |
| [`tmax/GOAL.md`](../tmax/GOAL.md) | Experimental-integrity rules and evaluation standard behind the ArtRL results |

---

## Architecture & Contracts

| Document | What it covers |
| --- | --- |
| [`docs/INTERFACES.md`](INTERFACES.md) | Public cross-package contracts (`__all__`), one-way import layering (`evolve` &rarr; `tmax` &rarr; `harness`), and seam contract tests |
| [`tmax/LAYOUT.md`](../tmax/LAYOUT.md) | On-disk `$TRL_BASE` contract between Trainer and Improver: mix versions, zero-variance signals, rewrites, and rollout records |
| [`harness/README.md`](../harness/README.md) | Per-task sandboxes (Daytona, Harbor compose), registered agent loops (Terminus-2, mini-SWE-agent, OpenHands, Claude Code), and `harness.generation` |
| [`backbone/README.md`](../backbone/README.md) | Overview of the two trainer backbones (`backbone/torchtitan/` with vendored `core/`, and `backbone/tinker/`) |
| [`tmax/README.md`](../tmax/README.md) | Main reference for tmax recipes, environment knobs, grading semantics, and logged metrics |

---

## Improver (`evolve`) & Datasets

| Document | What it covers |
| --- | --- |
| [`evolve/README.md`](../evolve/README.md) | Online Improver loop (`evolve/run_loop.py`), verification/audit checks, and task-package utilities |
| [`tmax/TASK_EVOLUTION.md`](../tmax/TASK_EVOLUTION.md) | Trainer-side zero-variance signal emission (`0/k` and `k/k`) and how it integrates with rollout batches |
| [`tmax/EVOLVE_LOOP.md`](../tmax/EVOLVE_LOOP.md) | Full lifecycle of one task through Improver rewriting, blind verification, probing, simplification, and mix publication |
| [`tmax/SEED_PIPELINE.md`](../tmax/SEED_PIPELINE.md) | Harbor seed task-tree layout, quality filters, and `prepare_rts_data.py` |
| [`evolve/PREPROCESSING.md`](../evolve/PREPROCESSING.md) | Build and verify training mixes with `evolve/preprocessing.py` |
| [`tmax/SANDBOX_SIZING.md`](../tmax/SANDBOX_SIZING.md) | Deriving per-task Daytona CPU, memory, and disk allocations from measured resource peaks |
| [`evolve/RUNBOOK.md`](../evolve/RUNBOOK.md) | Operating the continuous online Improver service and monitoring its outputs |
| [`evolve/CLAUDE.md`](../evolve/CLAUDE.md) | Engineering design principles and decision boundaries for `evolve/` |

---

## Training Backbones, GDN Parity & Examples

| Document | What it covers |
| --- | --- |
| [`examples/quickstart_rewrite/README.md`](../examples/quickstart_rewrite/README.md) | Offline replay of a real Terminal-Bench `r2 -> r3` task rewrite in `< 1 s` (no GPU or API keys) |
| [`examples/swe_tinker_free/README.md`](../examples/swe_tinker_free/README.md) | ArtRL on `ScaleAI/SWE-bench_Pro` on Tinker + OpenDaytona (`uv pip install -e ".[swe]"`) using `ArtRL` SDK |
| [`examples/sokoban_tinker/README.md`](../examples/sokoban_tinker/README.md) | ArtRL vs Fixed-task RL on Sokoban (`uv pip install -e ".[math]"`) |
| [`examples/math_tinker_free/README.md`](../examples/math_tinker_free/README.md) | ArtRL on math word problems (`uv pip install -e ".[math]"`) |
| [`backbone/tinker/README.md`](../backbone/tinker/README.md) | CPU/macOS-compatible Tinker cloud LoRA RL backbone: `art-rl tinker check`, `art-rl tinker smoke` (`alphabet_sort`), full training, billing, and HF export |
| [`backbone/torchtitan/rl/README.md`](../backbone/torchtitan/rl/README.md) | TorchTitan + vLLM + Monarch RL engine overview and component architecture |
| [`backbone/torchtitan/rl/models/GDN_BITWISE_PARITY.md`](../backbone/torchtitan/rl/models/GDN_BITWISE_PARITY.md) | Aligning Qwen3.5 Gated-DeltaNet (GDN) generator logprobs bitwise to the TorchTitan trainer |
| [`backbone/torchtitan/rl/models/GDN_UNIFIED_PREFILL.md`](../backbone/torchtitan/rl/models/GDN_UNIFIED_PREFILL.md) | Unified TorchTitan GDN prefill acceleration inside vLLM |
| [`tmax/runbook/README.md`](../tmax/runbook/README.md) | Provisioned-host entry point (`start.sh`, `launch_9b.sh`, `eval.sh`), host profiles, and W&amp;B accuracy observer |
| [`tmax/runbook/RUNBOOK.md`](../tmax/runbook/RUNBOOK.md) | Bringing up the pinned Linux/CUDA 13.0 GPU stack (`uv sync --project tmax/runbook`), complete env-var reference, and debugging guide |
| [`backbone/torchtitan/rl/examples/countdown/README.md`](../backbone/torchtitan/rl/examples/countdown/README.md) | Countdown RL with an online Improver on TorchTitan (`Qwen3-0.6B`) |
| [`backbone/torchtitan/rl/examples/dapo_math/README.md`](../backbone/torchtitan/rl/examples/dapo_math/README.md) | Single-turn DAPO-Math RL on TorchTitan wired to `ArtRL` |
| [`backbone/torchtitan/rl/examples/swe_r2e/README.md`](../backbone/torchtitan/rl/examples/swe_r2e/README.md) | SWE R2E coding-agent RL example with pluggable CLI harnesses (Claude Code) and Daytona sandboxes ([`RECIPE.md`](../backbone/torchtitan/rl/examples/swe_r2e/RECIPE.md)) |
| [`backbone/torchtitan/rl/examples/search_r1/README.md`](../backbone/torchtitan/rl/examples/search_r1/README.md) | Search-R1 multi-turn retrieval-augmented GRPO example |
| [`backbone/torchtitan/rl/observability/metrics/README.md`](../backbone/torchtitan/rl/observability/metrics/README.md) | RL trainer observability metrics reference |

---

## Contributing, Security & Agent Maps

| Document | What it covers |
| --- | --- |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | Local dev setup (`uv pip install -e ".[all]"`), `art-rl test`, lint/pre-commit rules, PR checklist, and `_HARNESS_FILES` stability |
| [`SECURITY.md`](../SECURITY.md) | Private vulnerability reporting, untrusted-agent sandbox boundaries, API key handling, and Improver/Verifier prompt-injection boundaries |
| [`CLAUDE.md`](../CLAUDE.md) | Concise repository map, import layering rule, CLI commands, and do-not-touch guardrails for coding agents |
| [`llms.txt`](../llms.txt) | Compact LLM-readable index of packages, entry points, and documentation paths |
| [`CHANGELOG.md`](../CHANGELOG.md) | Public release notes |
