#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public entry point for the ART-RL task evolution loop.

Defaults to the lightweight, single-host ``rewrite_pipeline`` (suitable for any
RL trainer using ``ArtRL``). Legacy paper-reproduction flags (``--reproduce``,
``--reproduce-scale``) remain available off by default for ``reproduce_loop``.

Usage:
    art-rl evolve --root ./exp-my-rl
    art-rl evolve --root ./exp-my-rl --once --dry --limit 1
    python evolve/run_loop.py --root ./exp-my-rl --once
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_evolve_on_path() -> None:
    """Ensure ``evolve/`` (and the checkout root) are importable."""
    evolve_dir = Path(__file__).resolve().parent
    repo_root = evolve_dir.parent
    for path in (str(repo_root), str(evolve_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)


def main(argv: list[str] | None = None) -> None:
    """Run ``rewrite_pipeline`` by default, or ``reproduce_loop`` when ``--reproduce`` is set."""
    _ensure_evolve_on_path()
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--reproduce", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--mode",
        choices=["examples", "reproduce"],
        default=None,
        help=argparse.SUPPRESS,
    )
    ap.add_argument("--reproduce-scale", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--scale", default="9b", help=argparse.SUPPRESS)
    known, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    if known.reproduce or known.mode == "reproduce":
        import reproduce_loop
        import rewrite_pipeline

        scale = known.reproduce_scale or known.scale
        rewrite_pipeline.apply_reproduce_defaults(scale)
        sys.argv = [sys.argv[0], *rest]
        reproduce_loop.main()
        return

    import rewrite_pipeline

    raise SystemExit(rewrite_pipeline.main(rest))


if __name__ == "__main__":
    main()
