# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build ART-RL SWE experiment roots backed by ``ScaleAI/SWE-bench_Pro``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from art_rl import ArtRL
from tmax import layout

from examples.swe_tinker_free import data


def write_root(
    root_dir: Path,
    train_rows: list[dict],
    eval_rows: list[dict],
    *,
    purpose: str = "swe-bench-pro-tinker-free",
) -> ArtRL:
    if (root_dir / "experiment.json").exists():
        raise SystemExit(f"{root_dir} is already initialized; refusing to overwrite")
    pool = ArtRL.open(
        root_dir,
        seed_tasks=train_rows,
        purpose=purpose,
        harder_ratio=1.0,
        easier_ratio=0.0,
    )
    lr = layout.Root(root_dir)
    eval_dir = lr.data / "evalsets"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows)
        + ("\n" if eval_rows else ""),
        encoding="utf-8",
    )
    return pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare ArtRL SWE-bench_Pro roots")
    ap.add_argument(
        "roots", nargs="+", type=Path, help="New experiment root directories"
    )
    ap.add_argument(
        "--train", type=int, default=48, help="Number of training tasks per root"
    )
    ap.add_argument(
        "--eval", type=int, default=16, help="Number of held-out eval tasks per root"
    )
    ap.add_argument(
        "--lang",
        default="go,js,python",
        help="Comma-separated languages from go,js,python,ts",
    )
    ap.add_argument(
        "--seed", type=int, default=0, help="Shuffle seed before splitting train/eval"
    )
    ap.add_argument(
        "--tasks-dir",
        type=Path,
        default=None,
        help="Optional local path to SWE-bench_Pro-os/v2/tasks",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("exp/cache/SWE-bench_Pro-os"),
        help="Sparse clone location if --tasks-dir is unset",
    )
    args = ap.parse_args(argv)
    langs = tuple(x.strip().lower() for x in args.lang.split(",") if x.strip())
    train_rows, eval_rows = data.build_swebench_pro_rows(
        train_n=args.train,
        eval_n=args.eval,
        languages=langs,
        seed=args.seed,
        tasks_dir=args.tasks_dir,
        cache_dir=args.cache_dir,
    )
    for r in args.roots:
        write_root(r, train_rows, eval_rows)
        print(
            f"[prepare] {r}: train={len(train_rows)} eval={len(eval_rows)} langs={langs}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
