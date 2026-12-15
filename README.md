<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/artrl-logo-dark.svg">
    <img src="assets/artrl-logo.svg" alt="ArtRL" width="340">
  </picture>
</p>

<h1 align="center">ArtRL: <ins>A</ins>daptively <ins>R</ins>ewriting <ins>T</ins>asks Online for Agentic <ins>RL</ins></h1>

<p align="center">
  <a href="https://yichuan-w.github.io/">Yichuan Wang</a><sup>1,2,*</sup>,
  <a href="https://zhifei.li/">Zhifei Li</a><sup>3,*</sup>,
  <a href="https://github.com/Fangzhou66">Fangzhou Zhao</a><sup>1,*</sup>,
  <a href="https://jiachengzhuml.github.io/">Jiacheng Zhu</a><sup>2</sup>,
  <a href="https://shuhuayu.github.io/">Shuhua Yu</a><sup>2</sup>,
  <a href="https://github.com/tianyu-l">Tianyu Liu</a><sup>2</sup>,
  <a href="https://github.com/dcci">Davide Italiano</a><sup>2</sup>,<br>
  <a href="https://www.cs.princeton.edu/~ravian/">Ravi Netravali</a><sup>3</sup>,
  <a href="https://tridao.me/">Tri Dao</a><sup>3</sup>,
  <a href="https://people.eecs.berkeley.edu/~alexdimakis/">Alex Dimakis</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~istoica/">Ion Stoica</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~matei/">Matei Zaharia</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~jegonzal/">Joseph E. Gonzalez</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>UC Berkeley &middot; <sup>2</sup>Meta Superintelligence Labs &middot; <sup>3</sup>Princeton University &middot; <sup>*</sup>Equal contribution
</p>

<p align="center">
  <b>Keep agentic RL climbing after fixed task pools saturate.</b><br>
  An asynchronous task-evolution SDK you can plug into any RL training loop in 4 lines of Python.
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a> &nbsp;&middot;&nbsp;
  <a href="#reproduce-our-paper">Reproduce Our Paper</a> &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/pdf/2612.21970">arXiv</a>
</p>

<p align="center">
  <a href="https://artrl.ai/"><b>&#127760; Explore ArtRL.ai: interactive figures, real rewritten tasks and rollout traces &rarr;</b></a>
</p>

---

**ArtRL** stands for **A**daptively **R**ewriting **T**asks Online for Agentic **RL**: rather than training on a fixed task pool, it rewrites tasks online while RL runs. Whenever an RL group hits zero variance (`all pass` or `all fail`), an asynchronous coding agent reads the rollout traces, writes a harder or easier version, verifies it in isolation, and hot-reloads it into training with **zero trainer wait**.

## Install

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/facebookresearch/ArtRL.git && cd ArtRL
uv pip install -e ".[dev,evolve]"
art-rl info && art-rl test smoke   # offline sanity check (~2s, no GPU or API keys)
```

Optional extras: `".[math]"` ($0 free-tier Tinker examples: Sokoban, math), `".[swe]"` (SWE-bench Pro on Tinker + Daytona), `".[tinker]"` (cloud LoRA RL on Tinker). For the full Linux/CUDA 13.0 TorchTitan GPU stack, run `uv sync --project tmax/runbook`.

## Quick Start

### 1. Plug ART-RL into any RL loop (4 lines)

ArtRL plugs into **TorchTitan, SkyRL, Tinker, veRL, TRL, OpenRLHF, or your own loop** through 4 lines of Python sharing a single directory root with the async evolver:

```python
from art_rl import ArtRL
pool = ArtRL.open("./exp-my-rl", seed_tasks="examples/quickstart_rewrite/tasks.jsonl", run="grpo-run-1")
batch = pool.sample(32)                              # auto hot-reloads evolved tasks (or `pool.sync(loader_batch)`)
pool.report(task, rewards=rewards, traces=traces)    # emits harder/easier signals on 0-variance groups
```

Start the asynchronous rewriter beside your trainer in a second terminal:

```bash
art-rl evolve --root ./exp-my-rl                     # add `--once --dry --limit 1` for an offline dry-run
```

### 2. Runnable Demos

#### &#129518; Countdown (TorchTitan, 20 min on GPU)

Trains `Qwen3-0.6B` for 80 steps on random arithmetic puzzles side by side: Fixed-task RL vs. online ART-RL rewriting (`demo.sh`). With zero hand-coded curriculum, ART-RL adapts 5-number tasks down to 3 numbers when unreachable and climbs to **16.4%** vs. **7.2%** on unseen 6-number tasks (**2.3x**):

| Held-out set | Fixed-task RL | ART-RL |
| --- | ---: | ---: |
| 4 numbers | 8.0% &rarr; 41.4% | 8.0% &rarr; **62.1%** (+20.7 pp) |
| 5 numbers | 1.2% &rarr; 14.3% | 1.2% &rarr; **27.5%** (1.9x) |
| 6 numbers | 0.0% &rarr; 7.2% | 0.0% &rarr; **16.4%** (2.3x) |

```bash
CD_MODEL=/path/to/Qwen3-0.6B RL_GPUS=0,0 ART_GPUS=1,1 \
  backbone/torchtitan/rl/examples/countdown/demo.sh "$HOME/experiments/countdown-demo"
```

Full walkthrough and per-seed results: [`backbone/torchtitan/rl/examples/countdown/README.md`](backbone/torchtitan/rl/examples/countdown/README.md).

#### &#128230; Sokoban on Tinker ($0 free tier)

Trains `Inkling-2-Mini` on Sokoban for **$0** on Tinker's free tier (requiring only `TINKER_API_KEY` and a logged-in Codex CLI). On identical held-out boards, ART-RL doubles accuracy on the hardest `10x10` 4-box boards (**39.5%** vs. **20.7%** Fixed-task RL):

<p align="center">
  <img src="assets/sokoban_results.png" alt="Sokoban held-out solve rate over training steps, Fixed-task RL vs ART-RL" width="760">
</p>

```bash
uv pip install -e ".[math]" && export TINKER_API_KEY=...
bash examples/sokoban_tinker/run.sh --smoke   # 4-step end-to-end check
bash examples/sokoban_tinker/run.sh           # full 60-step paired comparison
```

Details, `--base` paid playground, and paired bootstrap CIs: [`examples/sokoban_tinker/README.md`](examples/sokoban_tinker/README.md).

## Results

<p align="center">
  <img src="assets/results_curves.png" alt="Terminal-Bench 2.1 scaling curves across Qwen3.5 9B, 35B-A3B, and 122B-A10B over RL steps, and held-out transfer on SWE-bench Pro V2 and AutomationBench" width="100%">
</p>

- **Terminal-Bench 2.1 (RL alone, no SFT):** Delivers **1.7x to 2.0x** the RL gain of Fixed-task RL on avg@5 (**40.2%** vs. 31.0% on Qwen3.5-9B; **46.1%** vs. 39.6% on Qwen3.5-35B-A3B, beating 122B Base; **56.0%** vs. 50.8% on Qwen3.5-122B-A10B at step 200) and lifts pass@5 task coverage from 40.4% &rarr; **59.6%** (9B), 49.4% &rarr; **64.0%** (35B-A3B), and 61.8% &rarr; **73.0%** (122B-A10B).
- **Held-out domain &amp; harness transfer (Qwen3.5-9B):** Lifts SWE-bench Pro V2 to **57.2%** (vs. 54.1% Fixed / 40.3% Base), AutomationBench full pass to **21.7%** (vs. 16.2% / 10.6%), AIME 2025 to **93.9%** (vs. 88.3%), and HLE pass@3 to **25.2%** (vs. 20.9%), while beating Fixed-task RL by **+5 to +11** avg@5 across four unseen agent harnesses.
- **Verified &amp; hack-resistant:** **0 / 874** test leaks across audited revisions, and **0.0%** hack rate (`0 / 309`) on Impossible-LiveCodeBench (Terminus-2 conflicting split), with less than half the attempted-hack rate of Fixed-task RL (4.2% vs. 10.7%).
- **Zero trainer wait:** Median RL step time stays flat (**416.5 s** vs. 419.6 s Fixed-task RL, **5.1x** faster than synchronous rewriting), with **99%** of rewrites landing before the task returns.

## How It Works

<p align="center">
  <img src="assets/overview.png" alt="ArtRL training pipeline: RL trainer emitting all-pass/all-fail signals to asynchronous coding agents with two-level memory, decoupled verification, and sandboxed safeguards" width="100%">
</p>

- **Trace-guided rewriting:** Reads the live policy's execution traces to make mastered tasks harder (real domain constraints, edge cases) and unreachable tasks solvable (targeted scaffolding).
- **Two-level task memory:** Combines each task's own revision history with peer tasks' current outcomes to keep revisions calibrated to the live policy.
- **Decoupled verification:** A separate verifier session authors grading tests without seeing the reference solution; every revision must pass reference, untouched-workspace, and mock-attempt probes in fresh sandboxes.
- **Zero trainer wait:** `evolve/` runs asynchronously on CPU and atomically publishes versioned mixes (`data/mix/live.jsonl`) without ever pausing rollouts or gradient steps.

## More Examples &amp; Repository Layout

- [**SWE-bench Pro on Tinker + Daytona (`examples/swe_tinker_free/`)**](examples/swe_tinker_free/README.md): Multi-turn `mini-swe-agent` + OpenDaytona + shared `evolve.rewrite_pipeline` on `ScaleAI/SWE-bench_Pro` (`Inkling-2-Mini`: **46.9%** vs. **31.25%** Fixed-task RL at step 20).
- [**Math on Tinker's free tier (`examples/math_tinker_free/`)**](examples/math_tinker_free/README.md): $0 competition-math ART-RL vs. Fixed-task RL comparison.
- [**DAPO-Math on TorchTitan (`backbone/torchtitan/rl/examples/dapo_math/`)**](backbone/torchtitan/rl/examples/dapo_math/README.md): Async GPU math RL loop wired directly to `ArtRL.open` / `sync` / `report`.
- [**Offline Quickstart (`examples/quickstart_rewrite/`)**](examples/quickstart_rewrite/README.md): Local 4-step `sample` / `report` / `evolve` replay without GPUs or API keys.

<a id="layout"></a>

<details>
<summary><strong>CLI Reference, Repository Layout &amp; Full CPU Test Suites</strong></summary>

<br>

| Command | Action |
| --- | --- |
| `art-rl info` | Show versions, paths, installed extras, and API key status |
| `art-rl test [smoke\|rl\|evolve\|tmax\|examples\|core\|all]` | Run CPU pytest suites (`smoke` works under bare `.[dev]`) |
| `art-rl evolve --root <dir> [args...]` | Run the asynchronous task-evolution loop (`evolve/run_loop.py`) |
| `art-rl tinker <check\|smoke\|train\|billing>` | Pre-flight, `alphabet_sort` smoke, LoRA training, and billing on Tinker |
| `art-rl prepare-tb2 [args...]` | Build the 89-task Terminal-Bench 2.1 evaluation JSONL |
| `art-rl eval [args...]` | Run Terminal-Bench 2.1 evaluation (`tmax/runbook/eval.sh`) |
| `art-rl train [args...]` | Launch full TorchTitan RL training (`backbone.torchtitan.rl.train`) |

| Path | Description |
| --- | --- |
| `art_rl/` | Python SDK (`ArtRL` in `sdk.py`) and `art-rl` CLI (`cli.py`) |
| [`examples/sokoban_tinker/`](examples/sokoban_tinker/README.md) | $0 free-tier Tinker Sokoban example: Fixed-task RL vs ART-RL (`run.sh`) |
| [`examples/swe_tinker_free/`](examples/swe_tinker_free/README.md) | `ScaleAI/SWE-bench_Pro` on Tinker + OpenDaytona (`mini-swe-agent`) |
| [`examples/math_tinker_free/`](examples/math_tinker_free/README.md) | $0 free-tier Tinker math ART-RL example (`run.sh` and `run_comparison.sh`) |
| [`examples/quickstart_rewrite/`](examples/quickstart_rewrite/README.md) | Minimal offline `ArtRL` SDK integration replay (`demo.py`) |
| [`evolve/`](evolve/README.md) | Lightweight `rewrite_pipeline.py` (`default`), paper `--reproduce` loop (`reproduce_loop.py`), verification/audit checks |
| [`tmax/`](tmax/README.md) | Task environment, grading, on-disk contract (`LAYOUT.md`), dataset builders, and GPU launchers (`tmax/runbook/`) |
| [`harness/`](harness/README.md) | Sandboxes (Daytona, Harbor compose), agent loops (Terminus-2, mini-SWE-agent, OpenHands, Claude Code), and `harness.generation` |
| [`backbone/torchtitan/`](backbone/README.md) | TorchTitan RL engine (`rl/`), trainer-side task glue (`tmax/`), Countdown &amp; DAPO-Math examples, vendored TorchTitan core (`core/`) |
| [`backbone/tinker/`](backbone/tinker/README.md) | Cloud LoRA RL backbone on Tinker (`smoke_alphabet_sort.py`, `train.py`, `billing.py`, `export_hf.py`) |
| [`docs/`](docs/README.md) | Documentation hub (`README.md`) and cross-package interface contracts (`INTERFACES.md`) |
| `tests/rl/` | Unit and contract tests for SDK, CLI, RL engine, harness, and package layering |

Full CPU suites (matching [`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml)): `art-rl test all` (or individually: `rl`, `evolve`, `tmax`, `examples`, `core`). Coding-agent maps: [`CLAUDE.md`](CLAUDE.md), [`llms.txt`](llms.txt).

</details>

## Citation

**[ArtRL: Adaptively Rewriting Tasks Online for Agentic RL](https://arxiv.org/pdf/2612.21970)**
<sub>Yichuan Wang<sup>1,2,*</sup>, Zhifei Li<sup>3,*</sup>, Fangzhou Zhao<sup>1,*</sup>, Jiacheng Zhu<sup>2</sup>, Shuhua Yu<sup>2</sup>, Tianyu Liu<sup>2</sup>, Davide Italiano<sup>2</sup>, Ravi Netravali<sup>3</sup>, Tri Dao<sup>3</sup>, Alex Dimakis<sup>1</sup>, Ion Stoica<sup>1</sup>, Matei Zaharia<sup>1</sup>, Joseph E. Gonzalez<sup>1</sup> &nbsp;&middot;&nbsp; <sup>1</sup>UC Berkeley &middot; <sup>2</sup>Meta Superintelligence Labs &middot; <sup>3</sup>Princeton University</sub>

```bibtex
@misc{wang2026artrl,
  title={ArtRL: Adaptively Rewriting Tasks Online for Agentic RL},
  author={Yichuan Wang and Zhifei Li and Fangzhou Zhao and Jiacheng Zhu and Shuhua Yu and Tianyu Liu and Davide Italiano and Ravi Netravali and Tri Dao and Alex Dimakis and Ion Stoica and Matei Zaharia and Joseph E. Gonzalez},
  year={2026},
  eprint={2612.21970},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/pdf/2612.21970}
}
```

## Contributing, Acknowledgements &amp; License

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md). We thank Charlie Ruan, Rulin Shao, Qiuyang Mang, Dacheng Li, Shiyi Cao, Zhongzhi Li, Yihang Yao, Wenhao Chai, and Bo Peng for helpful discussions and feedback. Built on [TorchTitan](https://github.com/pytorch/torchtitan), [vLLM](https://github.com/vllm-project/vllm), and [Harbor](https://www.harborframework.com). Licensed under BSD 3-Clause ([`LICENSE`](LICENSE)).

## Reproduce Our Paper

Paper: [ArtRL: Adaptively Rewriting Tasks Online for Agentic RL](https://arxiv.org/pdf/2612.21970)

1. **Configure API keys &amp; rewriter credentials** (Daytona for isolated task sandboxes + Claude Code or Codex for the task-rewriting agent):
   ```bash
   export DAYTONA_API_KEY=dtn_...
   mkdir -p ~/.config/daytona && printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
   export ANTHROPIC_API_KEY=sk-ant-...   # or use Claude/Codex subscription sign-in (see REPRO_9B.md)
   ```
2. **Evaluate on Terminal-Bench 2.1** (89 tasks, `k=5`, Terminus-2 + Daytona):
   ```bash
   art-rl prepare-tb2 --out /abs/tb2_1_eval.jsonl
   TRL_VENV=$PWD/tmax/runbook/.venv art-rl eval --out /abs/evals/step-100 --data /abs/tb2_1_eval.jsonl --model /abs/Qwen3.5-9B
   ```
3. **Train with online task evolution on** (`uv sync --project tmax/runbook` for the CUDA 13.0 env; uses pinned [seed configuration](evolve/seeds.json) + [preprocessing checks](evolve/PREPROCESSING.md), or pass `--seed-config FILE` / `--prepared-dir DIR`):
   ```bash
   bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
       --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run   # then drop --dry-run
   ```
   - **Qwen3.5-9B &amp; multi-node Slurm/TCP launch:** [`tmax/runbook/REPRO_9B.md`](tmax/runbook/REPRO_9B.md) ([`repro_9b.sh`](tmax/runbook/repro_9b.sh), [`recipes/qwen35_9b.env`](tmax/runbook/recipes/qwen35_9b.env))
   - **Qwen3.5-35B-A3B &amp; Qwen3.5-122B-A10B MoE recipes:** [`tmax/runbook/REPRO_MOE.md`](tmax/runbook/REPRO_MOE.md) ([`recipes/qwen35_35b_a3b.env`](tmax/runbook/recipes/qwen35_35b_a3b.env), [`recipes/qwen35_122b_a10b.env`](tmax/runbook/recipes/qwen35_122b_a10b.env))
   - **Full docs &amp; standalone walkthrough:** [`docs/README.md`](docs/README.md) &middot; [`tmax/EVOLVE_QUICKSTART.md`](tmax/EVOLVE_QUICKSTART.md)

**Reproduced our numbers or hit a snag?** Independent reproductions help keep agentic RL results trustworthy — if you replicate any result or run into trouble along the way, please contact [Yichuan Wang](https://yichuan-w.github.io/) and [Zhifei Li](https://zhifei.li/), or [open an issue](https://github.com/facebookresearch/ArtRL/issues).
