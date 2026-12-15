<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/artrl-logo-dark.svg">
    <img src="assets/artrl-logo.svg" alt="ArtRL" width="260">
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
  <b>Evolve tasks online. Watch your RL climb.</b>
</p>

<p align="center">
  <a href="https://artrl.ai/"><b>&#127760; ArtRL.ai</b></a> &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/pdf/2612.21970"><b>arXiv</b></a> &nbsp;&middot;&nbsp;
  <a href="#results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;&middot;&nbsp;
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#reproduce-our-paper">Reproduce</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

---

**ArtRL** (**A**daptively **R**ewriting **T**asks Online for Agentic **RL**) keeps agentic RL climbing after fixed task pools saturate: whenever an RL group hits `all pass` or `all fail`, asynchronous coding agents read rollout traces, rewrite the task harder or easier, verify it in a fresh sandbox, and hot-reload it with **zero trainer wait**.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results_curves-dark.svg">
    <img src="assets/results_curves.svg" alt="Terminal-Bench 2.1 scaling curves across Qwen3.5 9B, 35B-A3B, and 122B-A10B over RL steps, and held-out transfer on SWE-bench Pro V2 and AutomationBench" width="100%">
  </picture>
</p>

- **Smaller models punch up a weight class (`pass@5` keeps expanding):** At 9B (`40.2%`), ArtRL overtakes 35B-A3B Fixed-task RL (`39.6%`); at 35B-A3B (`46.1%`), it overtakes 122B Base (`42.9%`). While fixed task pools plateau early, ArtRL keeps widening `pass@5` task coverage (`59.6%` at 9B, `64.0%` at 35B-A3B, `73.0%` at 122B-A10B).
- **Trace- and memory-guided rewrites recover dead groups with zero wait:** Fixed pools stall when ~47% of rollout groups land at `0/12` or `12/12` (zero advantage). Conditioning rewrites on rollout traces and two-level memory beats masked rewriting by **+7.6 pp** (`40.2%` vs. `32.6%`), while asynchronous rewriting keeps median RL step latency flat (**416.5 s** vs. 419.6 s Fixed, **5.1x** faster than sync rewriting).
- **Transfers out-of-domain without reward hacking:** Training on terminal tasks transfers zero-shot across unseen benchmarks (`AIME 2025` **93.9%**, `HLE` pass@3 **25.2%**) and four unseen agent harnesses (**+5 to +11** avg@5 over Fixed RL), with **0 / 874** leaked tests and **0.0%** hack rate (`0 / 309`) on Impossible-LiveCodeBench (attempted hacks drop from **10.7%** to **4.2%**).

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
    <img src="assets/overview.svg" alt="ArtRL training pipeline: RL trainer emitting all-pass/all-fail signals to asynchronous coding agents with two-level memory, decoupled verification, and sandboxed safeguards" width="100%">
  </picture>
</p>

- **Trace-guided rewriting:** Diagnoses live policy rollouts to make mastered tasks harder and unreachable tasks solvable via targeted scaffolding.
- **Two-level memory &amp; decoupled verifier:** Calibrates against revision history and peer outcomes, then checks reference, untouched-workspace, and mock-attempt probes in fresh sandboxes.
- **Asynchronous zero-wait loop:** `evolve/` runs on CPU beside any trainer and atomically swaps `data/mix/live.jsonl` without pausing rollouts or gradient steps.

## Install

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/facebookresearch/ArtRL.git && cd ArtRL
uv pip install -e ".[dev,evolve]" && art-rl test smoke
```

Optional extras: `".[swe,evolve]"` (SWE-bench Pro on Tinker + Daytona), `".[math]"` ($0 Tinker Sokoban &amp; math), `".[tinker]"` (cloud LoRA RL), or `uv sync --project tmax/runbook` (Linux/CUDA 13.0 TorchTitan GPU stack).

## Quick Start

### 1. Plug ART-RL into any RL loop (4 lines)

Works with **TorchTitan, SkyRL, Tinker, veRL, TRL, OpenRLHF, or your own loop** via 4 runnable lines of Python:

```python
from art_rl import ArtRL
pool = ArtRL.open("./exp", seed_tasks="examples/quickstart_rewrite/tasks.jsonl")
for task in pool.sample(1):  # hot-reloads evolved tasks (or `pool.sync(batch)`)
    pool.report(task, rewards=[1.0, 1.0], traces=["attempt 1...", "attempt 2..."])
```

Start the async rewriter in a second terminal (or replay a real `r2 -> r3` transition offline in `&lt; 1 s` with `python -m examples.quickstart_rewrite.demo`):

```bash
art-rl evolve --root ./exp   # add `--once --dry --limit 1` for an offline dry-run
```

### 2. Runnable Examples

- **SWE-bench Pro on Tinker ($0 free tier, main example):** Runs online ART-RL on [`ScaleAI/SWE-bench_Pro`](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) with `mini-swe-agent`, Daytona sandboxes, and `Inkling-2-Mini:free`. Across 20 matched steps (`Inkling-2-Mini`, 48 train / 16 held-out across 8 repos), ART-RL lifts held-out solve rate from **34.38% to 46.88%** (`+12.50 pp`, peaking at `50.00%`) while Fixed-task RL drops to **31.25%** (`-6.25 pp`, [SWE README](examples/swe_tinker_free/README.md)):

  ```bash
  uv pip install -e ".[swe,evolve]"
  export TINKER_API_KEY=... DAYTONA_API_KEY=... DAYTONA_API_URL=...
  python3 -m examples.swe_tinker_free.prepare roots exp/swe-artrl --train 48 --eval 16
  examples/swe_tinker_free/run.sh --base exp/swe-artrl --steps 20 --groups 4 --k 4  # or --smoke
  ```

- **&#128230; Sokoban on Tinker ($0 free tier, no sandbox needed):** `Inkling-2-Mini` on Tinker free tier doubles accuracy on hardest 10x10 4-box boards (**39.5%** vs. **20.7%**, [Sokoban README](examples/sokoban_tinker/README.md)):

  <p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/sokoban_results-dark.svg">
      <img src="assets/sokoban_results.svg" alt="Sokoban held-out solve rate over training steps, Fixed-task RL vs ART-RL" width="700">
    </picture>
  </p>

  ```bash
  uv pip install -e ".[math]" && export TINKER_API_KEY=...
  bash examples/sokoban_tinker/run.sh --smoke   # or drop --smoke for 60 steps
  ```

- **&#129518; Countdown (TorchTitan, 20 min on GPU):** Qwen3-0.6B online curriculum vs. Fixed-task RL, reaching **16.4%** vs. **7.2%** (**2.3x**) on unseen 6-number puzzles ([Countdown README](backbone/torchtitan/rl/examples/countdown/README.md)):

  ```bash
  CD_MODEL=/path/to/Qwen3-0.6B RL_GPUS=0,0 ART_GPUS=1,1 \
    backbone/torchtitan/rl/examples/countdown/demo.sh "$HOME/experiments/countdown-demo"
  ```

<a id="layout"></a>

<details>
<summary><strong>More Examples, CLI Reference &amp; Repository Layout</strong></summary>

<br>

**More Examples**

| Example | Description |
| --- | --- |
| [`examples/math_tinker_free/`](examples/math_tinker_free/README.md) | $0 free-tier Tinker math ART-RL vs. Fixed-task RL |
| [`backbone/torchtitan/rl/examples/dapo_math/`](backbone/torchtitan/rl/examples/dapo_math/README.md) | TorchTitan GPU DAPO-Math loop wired to `ArtRL` |
| [`examples/quickstart_rewrite/`](examples/quickstart_rewrite/README.md) | Offline 4-step `sample` / `report` / `evolve` replay without GPUs or API keys |

**CLI Reference &amp; Repository Layout**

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
| [`evolve/`](evolve/README.md) | Lightweight `rewrite_pipeline.py` (default) and paper `--reproduce` loop (`reproduce_loop.py`) |
| [`tmax/`](tmax/README.md) | Task environment, grading, on-disk contract (`LAYOUT.md`), and GPU launchers (`tmax/runbook/`) |
| [`harness/`](harness/README.md) | Sandboxes (Daytona, Harbor compose), agent loops, and `harness.generation` |
| [`backbone/torchtitan/`](backbone/README.md) | TorchTitan RL engine (`rl/`), `tmax/` glue, examples, and vendored core (`core/`) |
| [`backbone/tinker/`](backbone/tinker/README.md) | Cloud LoRA RL backbone on Tinker (`smoke_alphabet_sort.py`, `train.py`, `billing.py`, `export_hf.py`) |
| [`docs/`](docs/README.md) | Documentation hub (`README.md`) and cross-package contracts (`INTERFACES.md`) |
| `tests/rl/` | Unit and contract tests (`art-rl test all` matches [`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml)) |

Coding-agent maps: [`CLAUDE.md`](CLAUDE.md), [`llms.txt`](llms.txt).

</details>

## Reproduce Our Paper

1. Configure sandbox &amp; rewriter credentials (`DAYTONA_API_KEY` + `ANTHROPIC_API_KEY` or Claude/Codex sign-in; see [`REPRO_9B.md`](tmax/runbook/REPRO_9B.md)):
   ```bash
   export DAYTONA_API_KEY=dtn_... ANTHROPIC_API_KEY=sk-ant-...
   mkdir -p ~/.config/daytona && printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
   ```
2. Evaluate on Terminal-Bench 2.1 (89 tasks, `k=5`) or train Qwen3.5-9B / MoE recipes (`uv sync --project tmax/runbook`):
   ```bash
   art-rl prepare-tb2 --out /abs/tb2_1_eval.jsonl
   bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
       --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run   # drop --dry-run to launch
   ```
   Recipes: [`REPRO_9B.md`](tmax/runbook/REPRO_9B.md) &middot; [`REPRO_MOE.md`](tmax/runbook/REPRO_MOE.md) &middot; [`EVOLVE_QUICKSTART.md`](tmax/EVOLVE_QUICKSTART.md) &middot; [`evolve/seeds.json`](evolve/seeds.json)

**Reproduced our numbers or hit a snag?** Independent reproductions keep agentic RL results trustworthy. Please contact [Yichuan Wang](https://yichuan-w.github.io/) and [Zhifei Li](https://zhifei.li/), or [open an issue](https://github.com/facebookresearch/ArtRL/issues).

## Contributing, Acknowledgements &amp; License

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md). We thank Charlie Ruan, Rulin Shao, Qiuyang Mang, Dacheng Li, Shiyi Cao, Zhongzhi Li, Yihang Yao, Wenhao Chai, and Bo Peng for helpful discussions and feedback. Built on [TorchTitan](https://github.com/pytorch/torchtitan), [vLLM](https://github.com/vllm-project/vllm), and [Harbor](https://www.harborframework.com). Licensed under BSD 3-Clause ([`LICENSE`](LICENSE)).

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
