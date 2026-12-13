# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline smoke tests for ``examples.quickstart_rewrite``."""

from __future__ import annotations

import json
from pathlib import Path

from examples.quickstart_rewrite.demo import run_demo


def test_quickstart_rewrite_demo_runs_offline(tmp_path: Path) -> None:
    root = tmp_path / "exp-quickstart"
    summary = run_demo(root)
    assert summary["initial_mix_version"] == 1
    assert summary["reloaded_mix_version"] == 2
    assert summary["rewritten_rev"] == 3
    assert summary["post_rewrite_signal"] is None

    sig = json.loads(Path(summary["signal_path"]).read_text(encoding="utf-8"))
    assert sig["task"] == "debugging_20260416_031414_002"
    assert sig["direction"] == "harder"
    assert sig["solved"] == 12
    assert sig["total"] == 12
    assert (root / "evolution" / "ledger.jsonl").is_file()
