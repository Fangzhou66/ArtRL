# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and contract tests for the lightweight ``art_rl.ArtRL`` Python SDK."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from art_rl import ArtRL, cli
from tmax import layout, rollout_record

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestArtRLSDK:
    def test_open_initializes_layout_from_in_memory_and_jsonl(
        self, tmp_path: Path
    ) -> None:
        root_a = tmp_path / "exp-mem"
        pool_a = ArtRL.open(
            root_a,
            seed_tasks=[
                {"label": "task-a", "prompt": "Solve A"},
                {"task_id": "task-b", "prompt": "Solve B"},
            ],
            run="run-1",
            purpose="sdk-unit",
            seed=7,
        )
        assert pool_a.mix_version == 1
        assert len(pool_a) == 2
        assert (root_a / "experiment.json").is_file()
        assert (root_a / "data" / "mix" / "live.jsonl").is_file()
        assert (root_a / "runs" / "run-1" / "launch.json").is_file()

        seed_file = tmp_path / "seed.jsonl"
        seed_file.write_text(
            json.dumps({"label": "task-c", "prompt": "Solve C"}) + "\n",
            encoding="utf-8",
        )
        root_b = tmp_path / "exp-file"
        pool_b = ArtRL.open(root_b, seed_tasks=seed_file, run="run-file")
        assert len(pool_b) == 1
        assert pool_b.tasks[0]["metadata"]["rev"] == 0

        # Re-opening an already initialized root needs no seed_tasks.
        reopened = ArtRL.open(root_b, run="run-file")
        assert reopened.mix_version == 1
        assert len(reopened) == 1

    def test_open_uninitialized_without_seed_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="seed_tasks"):
            ArtRL.open(tmp_path / "missing-root")

    def test_report_emits_signals_and_rollouts_matching_evolve_contract(
        self, tmp_path: Path
    ) -> None:
        root_dir = tmp_path / "exp"
        pool = ArtRL.open(
            root_dir,
            seed_tasks=[
                {"label": "t-easy", "prompt": "Too easy", "metadata": {"rev": 0}},
                {"label": "t-hard", "prompt": "Too hard", "metadata": {"rev": 2}},
            ],
            run="grpo-1",
            seed=0,
        )

        # Mixed group carries gradient -> no signal written.
        assert pool.report(pool.tasks[0], rewards=[1.0, 0.0, 1.0, 0.0]) is None
        assert pool.status()["pending_signals"] == 0

        # All-pass group -> emits 'harder' signal + rollout JSONLs.
        harder_sig = pool.report(
            pool.tasks[0],
            rewards=[1.0, 1.0],
            traces=["echo ok", [{"turn": 1, "raw": "ls", "output": "a.txt"}]],
            agent="custom-agent",
        )
        assert harder_sig is not None and harder_sig.is_file()
        payload = json.loads(harder_sig.read_text(encoding="utf-8"))
        assert payload["task"] == "t-easy"
        assert payload["rev"] == 0
        assert payload["direction"] == "harder"
        assert payload["solved"] == 2
        assert payload["total"] == 2
        assert len(payload["attempts"]) == 2

        rec0 = pool.run.path / payload["attempts"][0]
        header, turns = rollout_record.read_record(rec0)
        assert header["task"] == "t-easy"
        assert header["agent"] == "custom-agent"
        assert header["reward"] == 1.0
        assert len(turns) == 1

        # All-fail group without traces -> emits 'easier' signal with empty attempts.
        easier_sig = pool.report(pool.tasks[1], rewards=[0.0, 0.0, 0.0])
        assert easier_sig is not None and easier_sig.is_file()
        easier = json.loads(easier_sig.read_text(encoding="utf-8"))
        assert easier["task"] == "t-hard"
        assert easier["rev"] == 2
        assert easier["direction"] == "easier"
        assert easier["solved"] == 0
        assert easier["attempts"] == []

        # Verify reproduce_loop's own signal parser accepts both signals cleanly.
        evolve_dir = str(REPO_ROOT / "evolve")
        if evolve_dir not in sys.path:
            sys.path.insert(0, evolve_dir)
        import reproduce_loop

        for sig_path in (harder_sig, easier_sig):
            parsed, err = reproduce_loop.read_signal(sig_path)
            assert err is None, err
            assert parsed is not None

        assert pool.status()["pending_signals"] == 2

    def test_sample_hot_reloads_new_mix_version(self, tmp_path: Path) -> None:
        root_dir = tmp_path / "exp-reload"
        pool = ArtRL.open(
            root_dir,
            seed_tasks=[{"label": "task-1", "prompt": "v1 prompt"}],
            run="run-reload",
            seed=42,
        )
        assert pool.sample(1)[0]["prompt"] == "v1 prompt"
        assert pool.mix_version == 1

        # Simulate evolve publishing v2 with an updated prompt & rev=1.
        root = layout.Root(root_dir)
        v2, _ = root.mix.publish(
            [
                json.dumps(
                    {
                        "label": "task-1",
                        "prompt": "v2 harder prompt",
                        "metadata": {"rev": 1},
                    }
                )
            ]
        )
        assert v2 == 2

        batch = pool.sample(1)
        assert pool.mix_version == 2
        assert batch[0]["prompt"] == "v2 harder prompt"
        assert batch[0]["metadata"]["rev"] == 1

    def test_get_and_sync_hot_reload_for_external_dataloaders(
        self, tmp_path: Path
    ) -> None:
        root_dir = tmp_path / "exp-sync"
        pool = ArtRL.open(
            root_dir,
            seed_tasks=[
                {"label": "t1", "prompt": "v1 prompt 1"},
                {"label": "t2", "prompt": "v1 prompt 2"},
            ],
            run="skyrl-run",
        )
        assert pool.get("t1")["prompt"] == "v1 prompt 1"  # type: ignore[index]
        assert pool.get("missing") is None

        root = layout.Root(root_dir)
        root.mix.publish(
            [
                json.dumps(
                    {"label": "t1", "prompt": "v2 prompt 1", "metadata": {"rev": 1}}
                ),
                json.dumps(
                    {"label": "t2", "prompt": "v1 prompt 2", "metadata": {"rev": 0}}
                ),
            ]
        )
        synced = pool.sync([{"task_id": "t1"}, "t2"])
        assert [r["prompt"] for r in synced] == ["v2 prompt 1", "v1 prompt 2"]

    def test_report_excludes_infra_failed_rollouts(self, tmp_path: Path) -> None:
        root_dir = tmp_path / "exp-infra"
        pool = ArtRL.open(
            root_dir,
            seed_tasks=[{"label": "t-crash", "prompt": "Solve crash"}],
            run="skyrl-run",
        )
        # All rollouts failed due to infra -> no fake easier signal emitted.
        assert (
            pool.report(
                pool.tasks[0],
                rewards=[0.0, 0.0],
                infra_failed=[True, True],
            )
            is None
        )
        # Remaining scored rollout passed, while one crashed -> harder over 1 scored attempt.
        sig_path = pool.report(
            pool.tasks[0],
            rewards=[1.0, 0.0],
            traces=["ok", "container timeout"],
            infra_failed=[False, True],
        )
        assert sig_path is not None
        payload = json.loads(sig_path.read_text(encoding="utf-8"))
        assert payload["direction"] == "harder"
        assert payload["solved"] == 1
        assert payload["total"] == 1
        rec_crash = pool.run.path / payload["attempts"][1]
        header, _ = rollout_record.read_record(rec_crash)
        assert header["infra_failed"] is True
        assert header["status"] == "error"

    def test_evolve_cli_root_flag_and_verifier_cmd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[list[str], dict[str, str] | None]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            seen.append((cmd, env))
            return 0

        monkeypatch.setattr(cli, "_run_subprocess", fake_run)
        exp_dir = tmp_path / "my-exp"
        rc = cli.main(
            ["evolve", "--root", str(exp_dir), "--once", "--dry", "--limit", "1"]
        )
        assert rc == 0
        assert len(seen) == 1
        cmd, env = seen[0]
        assert "--root" in cmd
        assert env is not None and env["ART_RL_ROOT"] == str(exp_dir.resolve())
        assert "EVOLVE_REWRITE_BUDGET_SEC" not in env

        seen.clear()
        rc_repro = cli.main(
            ["evolve", "--reproduce", "--root", str(exp_dir), "--once", "--dry"]
        )
        assert rc_repro == 0
        cmd_r, env_r = seen[0]
        assert "--root" not in cmd_r
        assert env_r is not None and env_r["TRL_BASE"] == str(exp_dir.resolve())
        assert env_r["EVOLVE_REWRITE_BUDGET_SEC"] == "3600"

    def test_rewrite_pipeline_shell_verifier(self, tmp_path: Path) -> None:
        from evolve.rewrite_pipeline import (
            _shell_verifier,
            RewriteCandidate,
            RewritePipeline,
        )

        root_dir = tmp_path / "exp-verify"
        pool = ArtRL.open(root_dir, seed_tasks=[{"label": "t1", "prompt": "v0"}])
        pool.report(pool.tasks[0], rewards=[0.0, 0.0], traces=["fail", "fail"])

        pipeline = RewritePipeline(root_dir)
        reject_v = _shell_verifier("echo bad >&2; exit 1")
        out_rej = pipeline.step(
            author=lambda _req: RewriteCandidate(prompt="v1"),
            verifier=reject_v,
        )
        assert len(out_rej) == 1 and out_rej[0].status == "rejected"
        assert "bad" in out_rej[0].reason

        pool.report(pool.tasks[0], rewards=[0.0, 0.0], traces=["fail", "fail"])
        check_py = (
            "import json, os; "
            "d = json.load(open(os.environ['ART_RL_CANDIDATE_JSON'])); "
            "assert d['candidate']['prompt'] == 'v1'"
        )
        accept_v = _shell_verifier(f'{sys.executable} -c "{check_py}"')
        out_ok = pipeline.step(
            author=lambda _req: RewriteCandidate(prompt="v1"),
            verifier=accept_v,
        )
        assert len(out_ok) == 1 and out_ok[0].status == "accepted"

    def test_rewrite_pipeline_yaml_config_loading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from evolve import rewrite_pipeline as rp

        cfg_path = tmp_path / "skyrl_evolve.yaml"
        root_dir = tmp_path / "exp-yaml"
        cfg_path.write_text(
            f"trainer_name: skyrl\nart_rl_root: {root_dir}\nevolve:\n  author: codex\n  parallel: 2\n  max_rewrites: 3\n",
            encoding="utf-8",
        )
        seen: dict[str, object] = {}

        def fake_run_loop(self, **kw):
            seen["root"] = self.root
            seen.update(kw)
            return []

        monkeypatch.setattr(rp.RewritePipeline, "run_loop", fake_run_loop)
        rc = rp.main(["--config", str(cfg_path), "--once", "--parallel", "5"])
        assert rc == 0
        assert seen["root"] == root_dir.resolve()
        assert seen["author"] == "codex"
        assert seen["parallel"] == 5
        assert seen["max_rewrites"] == 3
        assert seen["once"] is True
