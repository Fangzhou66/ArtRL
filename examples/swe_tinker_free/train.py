# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Group RL trainer on ``ScaleAI/SWE-bench_Pro`` with ``mini-swe-agent`` + OpenDaytona.

Defaults to Tinker's $0 free tier (``Inkling-2-Mini:free``); supports optional Tinker
models such as ``Qwen/Qwen3-8B`` or ``Qwen/Qwen3.5-4B`` when ``--allow-paid`` is passed.
Uses ``art_rl.ArtRL`` for sampling/hot-reload/signal emission and ``backbone.tinker``'s
chunked DPPO loss.

    python -m examples.swe_tinker_free.train --base exp/swe-artrl --steps 20
    python -m examples.swe_tinker_free.train --base exp/swe-artrl --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from art_rl import ArtRL
from tmax import layout

from examples.swe_tinker_free import data, grader
from examples.swe_tinker_free.model import (
    FREE_CONTEXT,
    FREE_MODEL,
    InklingChat,
    require_model,
    TinkerEpisodeAdapter,
    TurnTrace,
)


@dataclasses.dataclass
class EpisodeResult:
    rewards_idx: int
    reward: float
    finish_reason: str
    turns: int
    diff_bytes: int
    traces: list[TurnTrace]
    formatted_trace: list[dict[str, Any]]


@dataclasses.dataclass
class GroupResult:
    row: dict[str, Any]
    group: int
    episodes: list[EpisodeResult]

    @property
    def rewards(self) -> list[float]:
        return [ep.reward for ep in self.episodes]

    @property
    def solved(self) -> int:
        return sum(1 for ep in self.episodes if ep.reward >= 1.0)

    @property
    def kind(self) -> str:
        k = len(self.episodes)
        if self.solved == k:
            return "all_solved"
        if self.solved == 0:
            return "all_failed"
        return "mixed"


def training_samples_from_traces(
    groups: list[GroupResult],
    policy_version: int,
) -> list[Any]:
    """Convert multi-turn ``TurnTrace`` trajectories to centered-advantage ``TrainingSample``s."""
    from backbone.torchtitan.rl.types import RolloutTurnID, TrainingSample

    samples: list[TrainingSample] = []
    for g in groups:
        rewards = g.rewards
        if not rewards:
            continue
        mean = sum(rewards) / len(rewards)
        for r_idx, ep in enumerate(g.episodes):
            adv = ep.reward - mean
            for t in ep.traces:
                n = len(t.completion_tokens)
                if n == 0:
                    continue
                samples.append(
                    TrainingSample(
                        rollout_id=RolloutTurnID(
                            group_id=g.group,
                            rollout_id=r_idx,
                            turn_id=t.turn - 1,
                        ),
                        min_policy_version=policy_version,
                        max_policy_version=policy_version,
                        token_ids=list(t.prompt_tokens) + list(t.completion_tokens),
                        loss_mask=[False] * len(t.prompt_tokens) + [True] * n,
                        logprobs=[0.0] * len(t.prompt_tokens)
                        + list(t.completion_logprobs),
                        advantage=[0.0] * len(t.prompt_tokens) + [adv] * n,
                    )
                )
    return samples


async def run_episode(
    *,
    idx: int,
    row: dict[str, Any],
    client,
    chat: InklingChat,
    llm_sem: asyncio.Semaphore,
    sbx_sem: asyncio.Semaphore,
    max_turns: int,
    time_budget_sec: int,
    max_turn_tokens: int,
    meter=None,
) -> EpisodeResult:
    from harness.agents.miniswe import miniswe_agent
    from harness.agents.spec import AgentTask
    from harness.sandbox.daytona import DaytonaSandbox

    md = row["metadata"]
    iid = str(md["instance_id"])
    image = str(md["docker_image"])
    base_commit = str(md["base_commit"])
    tests_dir = Path(md["tests_dir"])
    adapter = TinkerEpisodeAdapter(
        client,
        chat,
        max_context_tokens=FREE_CONTEXT - 2048,
        max_turn_tokens=max_turn_tokens,
        sem=llm_sem,
        meter=meter,
    )
    finish_reason = "error"
    patch = ""
    reward = 0.0
    turns = 0
    try:
        print(
            f"[{layout.stamp()}] episode start task={iid} rollout={idx}",
            flush=True,
        )
        async with sbx_sem:
            sbx = DaytonaSandbox(
                image=image,
                dockerfile=data.sandbox_dockerfile(image),
                cpu=int(md.get("daytona_cpu", 1)),
                memory=int(md.get("daytona_mem_gb", 4)),
                disk_gb=int(md.get("daytona_disk_gb", 10)),
                labels={"artrl": "swe_train", "task": iid[:40]},
            )
            async with sbx:
                task = AgentTask(
                    session_id=f"swe-{iid[:18]}-{idx}",
                    instruction=str(row["prompt"]),
                    sandbox=sbx,
                    adapter=adapter,
                    max_turns=max_turns,
                    max_context_tokens=FREE_CONTEXT - 2048,
                    time_budget_sec=time_budget_sec,
                    format_streak_limit=5,
                )
                run = await miniswe_agent(task)
                finish_reason = run.finish_reason
                turns = run.turns
                patch = await grader.extract_patch(sbx, base_commit)
            if patch.strip():
                reward, _ = await grader.grade_patch(
                    image=image,
                    base_commit=base_commit,
                    tests_dir=tests_dir,
                    patch=patch,
                    task_id=iid,
                )
    except Exception as exc:  # noqa: BLE001 -- keep training group resilient to per-sandbox errors
        finish_reason = "error"
        reward = 0.0
        print(
            f"[{layout.stamp()}] episode error task={iid} rollout={idx} err={type(exc).__name__}: {exc}",
            flush=True,
        )
    print(
        f"[{layout.stamp()}] episode end task={iid} rollout={idx} "
        f"reward={reward:.1f} finish={finish_reason} turns={turns} diff={len(patch)}",
        flush=True,
    )

    formatted = [
        {
            "turn": t.turn,
            "raw": t.text[-1000:],
            "output": f"thinking={t.thinking_chars}",
        }
        for t in adapter.traces
    ]
    return EpisodeResult(
        rewards_idx=idx,
        reward=reward,
        finish_reason=finish_reason,
        turns=turns,
        diff_bytes=len(patch.encode("utf-8")),
        traces=adapter.traces,
        formatted_trace=formatted,
    )


async def run_groups(
    rows: list[dict[str, Any]],
    *,
    first_gid: int,
    k: int,
    client,
    chat: InklingChat,
    llm_sem: asyncio.Semaphore,
    sbx_sem: asyncio.Semaphore,
    max_turns: int,
    time_budget_sec: int,
    max_turn_tokens: int,
    meter=None,
) -> list[GroupResult]:
    async def one(i: int, row: dict[str, Any]) -> GroupResult:
        gid = first_gid + i
        episodes = await asyncio.gather(
            *(
                run_episode(
                    idx=j,
                    row=row,
                    client=client,
                    chat=chat,
                    llm_sem=llm_sem,
                    sbx_sem=sbx_sem,
                    max_turns=max_turns,
                    time_budget_sec=time_budget_sec,
                    max_turn_tokens=max_turn_tokens,
                    meter=meter,
                )
                for j in range(k)
            )
        )
        return GroupResult(row=row, group=gid, episodes=list(episodes))

    return list(await asyncio.gather(*(one(i, r) for i, r in enumerate(rows))))


async def evaluate(
    eval_rows: list[dict[str, Any]],
    *,
    samples: int,
    client,
    chat: InklingChat,
    llm_sem: asyncio.Semaphore,
    sbx_sem: asyncio.Semaphore,
    max_turns: int,
    time_budget_sec: int,
    max_turn_tokens: int,
) -> dict[str, Any]:
    groups = await run_groups(
        eval_rows,
        first_gid=-1000,
        k=samples,
        client=client,
        chat=chat,
        llm_sem=llm_sem,
        sbx_sem=sbx_sem,
        max_turns=max_turns,
        time_budget_sec=time_budget_sec,
        max_turn_tokens=max_turn_tokens,
    )
    finish: Counter[str] = Counter()
    solved_counts: list[int] = []
    per_problem: dict[str, int] = {}
    for g in groups:
        for ep in g.episodes:
            finish[ep.finish_reason] += 1
        solved_counts.append(g.solved)
        per_problem[str(g.row["task_id"])] = g.solved
    total_episodes = max(1, samples * len(eval_rows))
    return {
        "finish": dict(finish),
        "problems": len(eval_rows),
        "samples": samples,
        "accuracy": round(sum(solved_counts) / total_episodes, 4),
        "pass_at_samples": round(
            sum(1 for s in solved_counts if s > 0) / max(1, len(eval_rows)), 4
        ),
        "all_solved": sum(1 for s in solved_counts if s == samples),
        "all_failed": sum(1 for s in solved_counts if s == 0),
        "per_problem": per_problem,
    }


def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Offline check of root loading, centered multi-turn ``TrainingSample``s, and DPPO inputs."""
    import tinker
    from backbone.tinker import loss as loss_mod

    root_dir = Path(args.base)
    pool = ArtRL.open(root_dir, seed=args.seed)
    rows = pool.sample(args.groups, reload=True)
    groups: list[GroupResult] = []
    for i, row in enumerate(rows):
        eps = [
            EpisodeResult(
                rewards_idx=j,
                reward=1.0 if j % 2 == 0 else 0.0,
                finish_reason="submit" if j % 2 == 0 else "hit_max_turns",
                turns=1,
                diff_bytes=120 if j % 2 == 0 else 0,
                traces=[
                    TurnTrace(
                        turn=1,
                        prompt_tokens=[10, 11, 12],
                        completion_tokens=[13, 14],
                        completion_logprobs=[-0.2, -0.3],
                        text="```bash\necho dry\n```",
                        thinking_chars=12,
                        stop_reason="end_turn",
                    )
                ],
                formatted_trace=[{"turn": 1, "raw": "echo dry", "output": "ok"}],
            )
            for j in range(args.k)
        ]
        groups.append(GroupResult(row=row, group=i, episodes=eps))

    samples = training_samples_from_traces(groups, policy_version=0)
    datums, denominator, stats = loss_mod.batch_to_data(tinker, samples)
    assert len(datums) == len(samples) and denominator > 0
    return {
        "root": str(root_dir),
        "groups": len(groups),
        "training_samples": len(samples),
        "datums": len(datums),
        "denominator": denominator,
        "stats": stats,
        "mix_version": pool.mix_version,
    }


async def run_training(args: argparse.Namespace) -> None:
    import tinker
    from backbone.tinker import generate as gen_mod, loss as loss_mod

    model = require_model(args.model, allow_paid=args.allow_paid)
    root_dir = Path(args.base)
    pool = ArtRL.open(
        root_dir,
        run="swe-inkling",
        purpose="swe-bench-pro-tinker-free",
        harder_ratio=1.0,
        easier_ratio=0.0,
        seed=args.seed,
    )
    eval_path = pool.root.data / "evalsets" / "heldout.jsonl"
    eval_rows = data.read_rows(eval_path)[: (args.eval_limit or None)]

    svc = tinker.ServiceClient(user_metadata={"run": pool.run.name})
    rest = svc.create_rest_client()
    pool.run.trainer.mkdir(parents=True, exist_ok=True)
    state_file = pool.run.trainer / "state.json"
    state = (
        json.loads(state_file.read_text())
        if (args.resume and state_file.is_file())
        else None
    )
    if state is not None:
        training = await gen_mod.wait(
            svc.create_training_client_from_state_with_optimizer(state["state_path"])
        )
        first_step = int(state["step"]) + 1
        gid = int(state["gid"])
    else:
        training = await gen_mod.wait(
            svc.create_lora_training_client(base_model=model, rank=args.rank)
        )
        first_step = 0
        gid = 0

    dppo = await gen_mod.wait(
        svc.create_custom_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS)
    )
    sampling_client = await gen_mod.wait(
        training.save_weights_and_get_sampling_client()
    )
    chat = InklingChat(effort=args.effort)
    llm_sem = asyncio.Semaphore(args.llm_concurrency)
    sbx_sem = asyncio.Semaphore(args.sandbox_concurrency)
    free_prices = gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="Tinker: " + model)
    meter = gen_mod.SpendMeter(free_prices, 0.0, pool.run.trainer / "spend.jsonl")
    adam = tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.999, eps=1e-8)
    kept: list[str] = list((state or {}).get("kept", []))

    async def _run_and_log_eval(step_idx: int) -> None:
        eval_rec = {
            "stamp": layout.stamp(),
            "step": step_idx,
            "eval_set": "heldout",
            **await evaluate(
                eval_rows,
                samples=args.eval_samples,
                client=sampling_client,
                chat=chat,
                llm_sem=llm_sem,
                sbx_sem=sbx_sem,
                max_turns=args.max_turns,
                time_budget_sec=args.time_budget,
                max_turn_tokens=args.max_turn_tokens,
            ),
        }
        layout.append_jsonl(pool.run.trainer / "evals.jsonl", eval_rec)
        print(
            f"[{layout.stamp()}] [eval step={step_idx}] problems={eval_rec['problems']} "
            f"samples={eval_rec['samples']} acc={eval_rec['accuracy']:.4f} "
            f"pass@k={eval_rec['pass_at_samples']:.4f} finish={eval_rec['finish']}",
            flush=True,
        )

    for step in range(first_step, args.steps):
        if args.eval_every and eval_rows and step % args.eval_every == 0:
            await _run_and_log_eval(step)

        t0 = time.monotonic()
        rows = pool.sample(args.groups, reload=True)
        groups = await run_groups(
            rows,
            first_gid=gid,
            k=args.k,
            client=sampling_client,
            chat=chat,
            llm_sem=llm_sem,
            sbx_sem=sbx_sem,
            max_turns=args.max_turns,
            time_budget_sec=args.time_budget,
            max_turn_tokens=args.max_turn_tokens,
            meter=meter,
        )
        gid += len(groups)

        signals_emitted = 0
        for g in groups:
            sig = pool.report(
                g.row,
                rewards=g.rewards,
                traces=[ep.formatted_trace for ep in g.episodes],
                group=g.group,
                agent="miniswe",
            )
            if sig is not None:
                signals_emitted += 1

        train_samples = training_samples_from_traces(groups, step)
        datums, _, _loss_stats = (
            loss_mod.batch_to_data(tinker, train_samples)
            if train_samples
            else ([], 0, {})
        )
        if datums:
            await gen_mod.wait(training.forward_backward_custom(datums, dppo))
            await gen_mod.wait(training.optim_step(adam))
            sampling_client = await gen_mod.wait(
                training.save_weights_and_get_sampling_client()
            )

        finish_counts = Counter(ep.finish_reason for g in groups for ep in g.episodes)
        total_eps = sum(len(g.episodes) for g in groups)
        total_solved = sum(g.solved for g in groups)
        step_rec = {
            "stamp": layout.stamp(),
            "step": step,
            "mix_version": pool.mix_version,
            "solve_rate": round(total_solved / max(1, total_eps), 4),
            "mixed": sum(1 for g in groups if g.kind == "mixed"),
            "all_solved": sum(1 for g in groups if g.kind == "all_solved"),
            "all_failed": sum(1 for g in groups if g.kind == "all_failed"),
            "signals_emitted": signals_emitted,
            "samples": len(train_samples),
            "finish": dict(finish_counts),
            "rewrites_trained": [
                g.row["task_id"]
                for g in groups
                if int((g.row.get("metadata") or {}).get("rev", 0)) > 0
            ],
            "secs": round(time.monotonic() - t0, 1),
        }
        layout.append_jsonl(pool.run.trainer / "steps.jsonl", step_rec)
        print(
            f"[{layout.stamp()}] [step {step}] mix=v{pool.mix_version} solve={total_solved}/{total_eps} "
            f"mixed={step_rec['mixed']} solved={step_rec['all_solved']} failed={step_rec['all_failed']} "
            f"samples={len(train_samples)} finish={dict(finish_counts)} secs={step_rec['secs']}",
            flush=True,
        )

        saved = await gen_mod.wait(
            training.save_state(
                f"{pool.run.base.name}-step{step}", ttl_seconds=args.state_ttl
            )
        )
        kept.append(saved.path)
        while len(kept) > 2:
            old = kept.pop(0)
            try:
                await gen_mod.wait(rest.delete_checkpoint_from_tinker_path(old))
            except Exception:  # noqa: BLE001
                pass
        layout.write_json_atomic(
            state_file,
            {
                "stamp": layout.stamp(),
                "step": step,
                "gid": gid,
                "state_path": saved.path,
                "kept": kept,
            },
        )

    if args.eval_every and eval_rows and args.steps > first_step:
        await _run_and_log_eval(args.steps)

    (pool.run.trainer / "DONE").write_text("done\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Group RL trainer on ScaleAI/SWE-bench_Pro (Tinker free tier)"
    )
    ap.add_argument(
        "--base", type=Path, required=True, help="Experiment root created by prepare.py"
    )
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument(
        "--allow-paid",
        action="store_true",
        help="Allow paid Tinker models (e.g. Qwen/Qwen3-8B)",
    )
    ap.add_argument(
        "--effort",
        type=float,
        default=1.0,
        help="Inkling2 reasoning effort (0.0 to 1.0)",
    )
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument(
        "--groups", type=int, default=4, help="Task groups sampled per optimizer step"
    )
    ap.add_argument("--k", type=int, default=4, help="Rollouts per task group")
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--time-budget", type=int, default=480)
    ap.add_argument("--max-turn-tokens", type=int, default=8192)
    ap.add_argument("--llm-concurrency", type=int, default=16)
    ap.add_argument("--sandbox-concurrency", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-samples", type=int, default=2)
    ap.add_argument("--eval-limit", type=int, default=8)
    ap.add_argument("--state-ttl", type=int, default=14400)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        summary = dry_run(args)
        print(f"[swe-train dry-run] {summary}")
        return 0
    asyncio.run(run_training(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
