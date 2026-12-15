# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize SWE training steps, held-out evaluations, and evolution outcomes."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from tmax import layout


def chain(root: layout.Root) -> list[layout.Run]:
    runs = root.run_dirs()
    return runs


def load(base: Path) -> dict:
    root = layout.Root(base)
    steps: dict[int, dict] = {}
    evals: dict[tuple[str, int], dict] = {}
    runs = chain(root)
    for run in runs:
        for s in layout.read_jsonl(run.trainer / "steps.jsonl"):
            steps[int(s["step"])] = s
        for e in layout.read_jsonl(run.trainer / "evals.jsonl"):
            evals[(str(e["eval_set"]), int(e["step"]))] = e
    rewrites: Counter = Counter()
    for entry in layout.read_jsonl(root.evolution.ledger):
        rewrites[(entry.get("direction"), entry.get("status"))] += 1
    return {
        "base": str(base),
        "runs": [r.name for r in runs],
        "steps": steps,
        "evals": evals,
        "rewrites": rewrites,
    }


def render_report(bases: list[Path], *, markdown: bool = False) -> str:
    loaded = [load(b) for b in bases]
    lines: list[str] = []
    headers = [
        "Root",
        "Steps",
        "Mixed",
        "Solved",
        "Failed",
        "Rewrites(acc/rej)",
        "Eval",
    ]
    rows: list[list[str]] = [headers]
    for d in loaded:
        acc = sum(v for (_d, st), v in d["rewrites"].items() if st == "accepted")
        rej = sum(v for (_d, st), v in d["rewrites"].items() if st == "rejected")
        held = sorted(
            ((st, ev) for (es, st), ev in d["evals"].items() if es == "heldout"),
            key=lambda x: x[0],
        )
        if len(held) >= 2:
            eval_str = (
                f"{held[0][1]['accuracy']:.1%}->{held[-1][1]['accuracy']:.1%}"
                f" (step {held[0][0]}->{held[-1][0]})"
            )
        elif held:
            eval_str = f"{held[-1][1]['accuracy']:.1%} (step {held[-1][0]})"
        else:
            eval_str = "-"
        rows.append(
            [
                Path(d["base"]).name,
                str(len(d["steps"])),
                str(sum(int(s.get("mixed", 0)) for s in d["steps"].values())),
                str(sum(int(s.get("all_solved", 0)) for s in d["steps"].values())),
                str(sum(int(s.get("all_failed", 0)) for s in d["steps"].values())),
                f"{acc}/{rej}",
                eval_str,
            ]
        )
    if markdown:
        lines.append("| " + " | ".join(rows[0]) + " |")
        lines.append("|" + "|".join(" ---: " for _ in rows[0]) + "|")
        for r in rows[1:]:
            lines.append("| " + " | ".join(r) + " |")
    else:
        widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
        for idx, r in enumerate(rows):
            lines.append("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))
            if idx == 0:
                lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report SWE ArtRL metrics")
    ap.add_argument("bases", nargs="+", type=Path)
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args(argv)
    print(render_report(args.bases, markdown=args.markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
