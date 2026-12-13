# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline CPU tests for ``examples/swe_tinker_free``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.swe_tinker_free import author, data, grader, prepare, report, train
from examples.swe_tinker_free.model import FREE_MODEL, require_model, TurnTrace


def test_require_model_guards_free_tier() -> None:
    assert require_model(FREE_MODEL) == FREE_MODEL
    assert require_model("Qwen/Qwen3-8B", allow_paid=True) == "Qwen/Qwen3-8B"
    with pytest.raises(SystemExit):
        require_model("Qwen/Qwen3-8B")


def test_sandbox_dockerfile_includes_user_root_for_apk() -> None:
    df = data.sandbox_dockerfile("ghcr.io/example/alpine:v1")
    assert "FROM ghcr.io/example/alpine:v1" in df
    assert "USER root" in df
    assert "apk add --no-cache grep" in df


def test_grade_patch_empty_and_mocked_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # Empty patch must score 0.0 without creating a sandbox.
    calls: list[str] = []

    class FailSandbox:
        def __init__(self, **_kwargs):
            calls.append("created")

    monkeypatch.setattr(grader, "DaytonaSandbox", FailSandbox)
    r0, info0 = asyncio.run(
        grader.grade_patch(
            image="img",
            base_commit="abc",
            tests_dir=tests_dir,
            patch="",
            task_id="t0",
        )
    )
    assert r0 == 0.0 and info0["skipped"] == "empty_patch"
    assert calls == []

    class FakeSandbox:
        def __init__(self, **_kwargs):
            self.files: dict[str, bytes] = {}
            self.cmds: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def write_file(self, path: str, content: bytes) -> None:
            self.files[path] = content

        async def exec(self, cmd: str, **_kwargs):
            self.cmds.append(cmd)
            if "reward.txt" in cmd:
                return (0, "1\n", "")
            return (0, "", "")

    monkeypatch.setattr(grader, "DaytonaSandbox", FakeSandbox)
    r1, info1 = asyncio.run(
        grader.grade_patch(
            image="img",
            base_commit="abc",
            tests_dir=tests_dir,
            patch="diff --git a/x b/x\n",
            task_id="t1",
        )
    )
    assert r1 == 1.0 and info1["test_rc"] == 0


def test_prepare_dry_run_author_and_report_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_dir = tmp_path / "v2" / "tasks"
    rows = []
    for idx in range(4):
        iid = f"instance_repo__p-{idx}"
        tdir = tasks_dir / iid
        (tdir / "tests").mkdir(parents=True)
        (tdir / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
        (tdir / "instruction.md").write_text(f"Fix issue {idx} cleanly.\n")
        rows.append(
            {
                "instance_id": iid,
                "repo": f"org/repo-{idx % 2}",
                "repo_language": "go" if idx % 2 == 0 else "js",
                "base_commit": f"deadbeef{idx}",
                "docker_image": f"ghcr.io/example/img:{idx}",
            }
        )

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        type("FakeDS", (), {"load_dataset": staticmethod(lambda *_a, **_kw: rows)}),
    )
    train_rows, eval_rows = data.build_swebench_pro_rows(
        train_n=3, eval_n=1, languages=("go", "js"), seed=0, tasks_dir=tasks_dir
    )
    assert len(train_rows) == 3 and len(eval_rows) == 1

    root = tmp_path / "exp-swe"
    pool = prepare.write_root(root, train_rows, eval_rows)
    assert (root / "data" / "evalsets" / "heldout.jsonl").is_file()

    # Exercise trainer offline dry-run -> DPPO datum shapes.
    dry = train.dry_run(argparse.Namespace(base=str(root), groups=2, k=4, seed=0))
    assert dry["groups"] == 2 and dry["training_samples"] == 8

    # Emit an all-fail signal and rewrite via shared RewritePipeline + SWE_PROMPT_OVERRIDE.
    sample_task = pool.sample(1)[0]
    pool.report(
        sample_task,
        rewards=[0.0, 0.0, 0.0, 0.0],
        traces=[[{"turn": 1, "raw": "ls -la", "output": "ok"}] for _ in range(4)],
        group=0,
        agent="miniswe",
    )

    seen_prompts: list[str] = []

    def fake_author_cli(backend: str, prompt: str, session_dir: Path, **_kwargs):
        seen_prompts.append(prompt)
        return (
            json.dumps(
                {
                    "prompt": str(sample_task["prompt"])
                    + "\nHint: check module tests under ./pkg/.",
                    "reason": "added reproduction scoping hint",
                }
            ),
            {"seconds": 0.1},
        )

    import evolve.rewrite_pipeline as rp

    monkeypatch.setattr(rp, "invoke_cli_author", fake_author_cli)
    outcomes = author.run_author(root, author="claude", once=True)
    assert len(outcomes) == 1 and outcomes[0].status == "accepted"
    assert "Fix issue" in seen_prompts[0]
    assert "ls -la" in seen_prompts[0]

    reloaded = pool.sample(len(pool), reload=True)
    updated = next(r for r in reloaded if r["task_id"] == sample_task["task_id"])
    assert updated["metadata"]["rev"] == 1
    assert "scoping" not in updated["prompt"] and "./pkg/" in updated["prompt"]

    # Check report rendering against the initialized root.
    txt = report.render_report([root], markdown=True)
    assert "exp-swe" in txt and "1/0" in txt


def test_training_samples_from_traces_centered_advantages() -> None:
    t0 = TurnTrace(1, [1, 2], [3, 4], [-0.1, -0.2], "ok", 5, "end_turn")
    group = train.GroupResult(
        row={"task_id": "t0", "prompt": "p", "metadata": {}},
        group=7,
        episodes=[
            train.EpisodeResult(0, 1.0, "submit", 1, 10, [t0], []),
            train.EpisodeResult(1, 0.0, "hit_max_turns", 1, 0, [t0], []),
        ],
    )
    samples = train.training_samples_from_traces([group], policy_version=3)
    assert len(samples) == 2
    assert samples[0].loss_mask == [False, False, True, True]
    assert samples[0].advantage == [0.0, 0.0, 0.5, 0.5]
    assert samples[1].advantage == [0.0, 0.0, -0.5, -0.5]


def test_run_sh_dry_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "bash",
            "examples/swe_tinker_free/run.sh",
            "--dry-run",
            "--smoke",
            "--base",
            str(tmp_path / "swe"),
        ],
        cwd=repo_root,
        env={**os.environ, "PY": sys.executable, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY: would prepare" in proc.stdout


def test_tinker_episode_adapter_records_real_spend_meter(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backbone.tinker import generate as gen_mod

    from examples.swe_tinker_free.model import TinkerEpisodeAdapter

    class FakeChat:
        def render_payload(self, _system: str, _messages: list[dict]):
            return [10, 11, 12], object()

        def stop(self) -> list[int]:
            return [2]

        @staticmethod
        def parse(_parser, _tokens: list[int]):
            return "```bash\nls\n```", 4, None

    class FakeClient:
        async def sample(self, **_kwargs):
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=[20, 21],
                        logprobs=[-0.1, -0.2],
                        stop_reason="stop",
                    )
                ]
            )

    meter = gen_mod.SpendMeter(
        gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="free"),
        0.0,
        tmp_path / "missing_dir" / "spend.jsonl",
    )
    adapter = TinkerEpisodeAdapter(FakeClient(), FakeChat(), meter=meter)
    out = asyncio.run(
        adapter.complete(
            "s0", {"system": "sys", "messages": [{"role": "user", "content": "hi"}]}
        )
    )
    assert out is not None and out["usage"] == {"input_tokens": 3, "output_tokens": 2}
    assert meter.tokens["prefill"] == 3 and meter.tokens["sample"] == 2
