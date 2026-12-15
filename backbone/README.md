# backbone: the trainers

Two trainers run the same tasks, agent, sandboxes, grading and evolve loop:

| | |
|---|---|
| `torchtitan/` | the reference backbone: the RL engine (`rl/`), the trainer glue and recipes for these tasks (`tmax/`, including `config_registry.py`), and the self-contained vendored TorchTitan core (`core/`) |
| `tinker/` | the same recipe with Tinker as generator and LoRA trainer: [`tinker/README.md`](tinker/README.md) |

Who depends on whom: a backbone may import `evolve`, `tmax` and `harness`, and none of those
imports a backbone at run time. The TorchTitan backbone imports all three; the Tinker backbone
imports `tmax` and reaches `harness` and its generation contract (`harness.generation`) through
it. A trainer drives a rollouter through `RolloutSource` and hands it a `GenerateFn`, so a
different trainer needs no change in the task set or the harness; the contracts are in
[`docs/INTERFACES.md`](../docs/INTERFACES.md).

[`torchtitan/rl/README.md`](torchtitan/rl/README.md) describes TorchTitan RL's manual component
setup; root `uv pip install -e ".[all]"` installs the full stack cleanly, and
`uv sync --project tmax/runbook` installs the pinned CUDA 13.0 GPU cluster lockfile.

`torchtitan/core/` is vendored directly in this repository (no git submodules or patch
scripts) and wired automatically by `uv pip install -e ".[all]"` with no manual `PYTHONPATH`
required.
