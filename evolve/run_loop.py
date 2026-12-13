#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public entry point for the ART-RL task evolution loop.

Supports both full paper reproduction mode (``--reproduce`` / ``--mode reproduce``,
applying the 9B / 35B-A3B / 122B-A10B recipe defaults and delegating to
``evolve_ondella``) and minimal examples mode (``--mode examples``, delegating to
``rewrite_pipeline``). Calling ``main()`` with no mode flag preserves direct
delegation to ``evolve_ondella.main()``.

Usage:
    python evolve/run_loop.py --once --dry --limit 1
    python evolve/run_loop.py --reproduce --scale 9b --interval 120 --workers 128
    python evolve/run_loop.py --mode examples --root /tmp/exp --once
    art-rl evolve --once --dry --limit 1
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


def main() -> None:
    """Dispatch between full ``evolve_ondella`` (or ``--reproduce``) and ``--mode examples``."""
    _ensure_evolve_on_path()
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--reproduce", action="store_true")
    ap.add_argument("--mode", choices=["examples", "reproduce"], default=None)
    ap.add_argument("--scale", default="9b")
    known, rest = ap.parse_known_args(sys.argv[1:])

    if known.mode == "examples":
        import rewrite_pipeline

        raise SystemExit(rewrite_pipeline.main(rest))

    if known.reproduce or known.mode == "reproduce":
        import rewrite_pipeline

        rewrite_pipeline.apply_reproduce_defaults(known.scale)
        sys.argv = [sys.argv[0], *rest]

    import evolve_ondella

    evolve_ondella.main()


if __name__ == "__main__":
    main()
