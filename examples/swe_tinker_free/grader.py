# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Patch extraction and sandboxed verifier grading for ``ScaleAI/SWE-bench_Pro``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.sandbox.daytona import DaytonaSandbox

from examples.swe_tinker_free.data import sandbox_dockerfile


async def extract_patch(sandbox: DaytonaSandbox, base_commit: str) -> str:
    """Capture the agent's working-tree diff against ``base_commit`` inside ``/app``."""
    _rc, diff_out, _err = await sandbox.exec(
        f"cd /app && git diff {base_commit} -- .",
        timeout=60,
        check=False,
    )
    return diff_out or ""


async def grade_patch(
    *,
    image: str,
    base_commit: str,
    tests_dir: Path,
    patch: str,
    task_id: str,
    cpu: int = 1,
    memory: int = 4,
    disk_gb: int = 10,
    timeout_sec: int = 300,
) -> tuple[float, dict[str, Any]]:
    """Run ``/tests/test.sh`` in a clean verifier sandbox on ``patch``."""
    if not patch.strip():
        return 0.0, {"skipped": "empty_patch", "diff_bytes": 0}
    vsbx = DaytonaSandbox(
        image=image,
        dockerfile=sandbox_dockerfile(image),
        cpu=cpu,
        memory=memory,
        disk_gb=disk_gb,
        labels={"artrl": "swe_grade", "task": task_id[:40]},
    )
    async with vsbx:
        await vsbx.exec("mkdir -p /tests /logs/verifier", timeout=30, check=True)
        for path in sorted(tests_dir.iterdir()):
            if path.is_file():
                await vsbx.write_file(f"/tests/{path.name}", path.read_bytes())
        await vsbx.write_file("/tmp/agent.patch", patch.encode("utf-8"))
        rc, _, apply_err = await vsbx.exec(
            f"cd /app && git reset --hard {base_commit} && git clean -fd && git apply /tmp/agent.patch",
            timeout=60,
            check=False,
        )
        if rc != 0:
            return 0.0, {
                "apply_failed": (apply_err or "")[:300],
                "diff_bytes": len(patch.encode()),
            }
        test_rc, _, _ = await vsbx.exec(
            "bash /tests/test.sh", timeout=timeout_sec, check=False
        )
        _, rw_out, _ = await vsbx.exec(
            "cat /logs/verifier/reward.txt 2>/dev/null || echo 0",
            timeout=30,
            check=False,
        )
        reward = 1.0 if (rw_out or "").strip() == "1" else 0.0
        return reward, {"test_rc": test_rc, "diff_bytes": len(patch.encode())}
