# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset loaders and Dockerfile helpers for ``ScaleAI/SWE-bench_Pro``."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Any

SWE_PRO_DATASET = "ScaleAI/SWE-bench_Pro"
SWE_PRO_OS_REPO = "https://github.com/scaleapi/SWE-bench_Pro-os.git"
SWE_PRO_OS_REF = "v2.0.0"

# Repositories whose base images deterministically fail container init (`uname failed (exit=0)`)
# under Daytona sandboxed exec.
DEFAULT_EXCLUDED_REPOS = frozenset(
    {
        "protonmail/webclients",
        "gravitational/teleport",
    }
)

# Alpine images (e.g. teleport, vuls) ship BusyBox grep which lacks `grep -b`
# needed by Daytona's exec wrapper; switch to root so apk succeeds regardless of
# container default USER.
GNU_GREP_BLOCK = (
    "\nUSER root\n"
    "RUN if command -v apk >/dev/null 2>&1 && ! grep --version 2>/dev/null | grep -q GNU; "
    "then apk add --no-cache grep || true; fi\n"
)


def sandbox_dockerfile(image: str) -> str:
    """Return a Dockerfile wrapping ``image`` with GNU grep compatibility."""
    return f"FROM {image}\n{GNU_GREP_BLOCK}"


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def fetch_tasks_dir(cache_dir: Path) -> Path:
    """Ensure ``scaleapi/SWE-bench_Pro-os`` ``v2/tasks`` is checked out locally."""
    tasks_dir = cache_dir / "v2" / "tasks"
    if tasks_dir.is_dir() and any(tasks_dir.iterdir()):
        return tasks_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "--branch",
            SWE_PRO_OS_REF,
            SWE_PRO_OS_REPO,
            str(cache_dir),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(cache_dir), "sparse-checkout", "set", "v2/tasks"],
        check=True,
    )
    return tasks_dir


def _interleave_by_repo(
    rows: list[dict[str, Any]], rng: random.Random
) -> list[dict[str, Any]]:
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_repo.setdefault(str(row["metadata"]["repo"]), []).append(row)
    repos = sorted(by_repo)
    for bucket in by_repo.values():
        rng.shuffle(bucket)
    out: list[dict[str, Any]] = []
    idx = 0
    while any(by_repo.values()):
        repo = repos[idx % len(repos)]
        if by_repo[repo]:
            out.append(by_repo[repo].pop(0))
        idx += 1
    return out


def build_swebench_pro_rows(
    *,
    train_n: int = 48,
    eval_n: int = 16,
    languages: tuple[str, ...] = ("go", "js", "python"),
    seed: int = 0,
    tasks_dir: Path | None = None,
    cache_dir: Path | None = None,
    exclude_repos: frozenset[str] = DEFAULT_EXCLUDED_REPOS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ``ScaleAI/SWE-bench_Pro`` rows formatted for ``ArtRL.open`` + ``DaytonaSandbox``."""
    from datasets import load_dataset

    resolved_tasks = tasks_dir or fetch_tasks_dir(
        cache_dir or Path("exp/cache/SWE-bench_Pro-os")
    )
    ds = load_dataset(SWE_PRO_DATASET, split="test")
    candidates: list[dict[str, Any]] = []
    for raw in ds:
        lang = str(raw.get("repo_language") or "").lower()
        if lang not in languages:
            continue
        repo_name = str(raw.get("repo") or "")
        if repo_name in exclude_repos:
            continue
        iid = str(raw["instance_id"])
        tdir = resolved_tasks / iid
        if (
            not (tdir / "tests" / "test.sh").is_file()
            or not (tdir / "instruction.md").is_file()
        ):
            continue
        instruction = (tdir / "instruction.md").read_text(
            encoding="utf-8", errors="replace"
        )
        candidates.append(
            {
                "task_id": iid,
                "label": iid,
                "prompt": instruction,
                "metadata": {
                    "rev": 0,
                    "corpus": SWE_PRO_DATASET,
                    "instance_id": iid,
                    "repo": str(raw["repo"]),
                    "repo_language": lang,
                    "base_commit": str(raw["base_commit"]),
                    "docker_image": str(raw["docker_image"]),
                    "tests_dir": str((tdir / "tests").resolve()),
                },
            }
        )
    rng = random.Random(seed)
    ordered = _interleave_by_repo(candidates, rng)
    need = train_n + eval_n
    if len(ordered) < need:
        raise ValueError(
            f"requested train_n={train_n} + eval_n={eval_n} = {need}, "
            f"only {len(ordered)} matching tasks in languages={languages}"
        )
    return ordered[:train_n], ordered[train_n:need]
