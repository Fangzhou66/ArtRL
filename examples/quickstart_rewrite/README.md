# Quick Start: How ArtRL Rewrites Saturated Tasks

This walkthrough shows the mechanics of `ArtRL` in under a second with no GPU, sandbox, or API key, replaying an actual rewrite transition recorded from our Terminal-Bench 2.1 paper run (`debugging_20260416_031414_002`, `r2 -> r3`).

In live training, two independent processes communicate through files under one experiment root:

1. **Your RL trainer** draws tasks from `pool.sample(...)` (or refreshes an external DataLoader batch via `pool.sync(...)`) and reports each group's rewards and traces via `pool.report(...)`. Groups with all-pass or all-fail scored rollouts emit a signal file (`runs/<run>/signals/*.json`); mixed groups carry gradient and emit nothing.
2. **The async rewriter** (`art-rl evolve --root <dir>` or `art-rl evolve --config my.yaml`) watches `signals/`, reads the student traces, runs a coding agent (`codex` or `claude` CLI), optionally validates candidates via `--verifier-cmd` (or a Python `verifier` callback on `RewritePipeline`), and atomically writes the rewritten revision into `data/mix/live.jsonl`. The trainer picks it up automatically on the next `pool.sample(...)` / `pool.sync(...)` with zero trainer pause.

## Recorded Example (`ipv4-checksum`, `r2 -> r3`)

- **`r2` hits 12/12 (zero gradient):** The policy solves all 12 rollouts in group 11820 (`debugging_20260416_031414_002`, fixing the RFC 1071 receiver check in `checksum.c`).
- **`harder` rewrite (`step3_r2_to_r3`):** The rewriter updates `/app/analyzer.c` so it passes raw bytes past the Ethernet header rather than pre-slicing `ip_header_len`, and adds `packet8.bin`—an IGMP Router Alert packet whose IPv4 header carries 4 bytes of options (24 bytes total instead of 20). Now `checksum.c` must parse the IPv4 IHL field itself without breaking earlier packets.
- **`r3` restores mixed gradient (`10/12`, then `9/12`):** On the very next reload in group 13446, 10/12 attempts solve the rewritten task (`9/12` in group 14204), turning a saturated prompt back into non-zero RL advantage.

## Run Offline

```bash
python -m examples.quickstart_rewrite.demo
```

Pass `--root /tmp/exp-quickstart` to inspect the generated files (`data/mix/live.jsonl`, `runs/<run>/signals/`, `runs/<run>/rollouts/`, `evolution/ledger.jsonl`), or `--keep` when using the default temporary directory.

To run the live coding-agent rewriter instead of this recorded replay on your own tasks:

```bash
art-rl evolve --root ./exp-quickstart   # runs claude/codex CLI rewrite pipeline against the root
```
