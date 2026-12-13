# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-task decisions read off a task's attempt index.

The index is what ``evolve_ondella._index_attempts`` returns: one line per
attempt with ``run``, ``group``, ``rev``, ``reward`` and ``infra_failed``.
"""

from __future__ import annotations


def training_groups(index: list[dict]) -> list[dict]:
    """Scored training groups, one dict each: ``rev``, ``run``, ``group``,
    ``solved``, ``total``. Validation groups (negative group id) and
    infra-failed attempts are left out. Ordered by rev, then run, then group."""
    groups: dict[tuple, list[dict]] = {}
    for e in index:
        if e.get("infra_failed") or e.get("group") is None or e.get("rev") is None:
            continue
        if int(e["group"]) < 0:
            continue
        groups.setdefault((int(e["rev"]), str(e["run"]), int(e["group"])), []).append(e)
    return [
        {
            "rev": rev,
            "run": run,
            "group": group,
            "solved": sum(1 for a in attempts if (a.get("reward") or 0) >= 1.0),
            "total": len(attempts),
        }
        for (rev, run, group), attempts in sorted(groups.items())
    ]


def last_mixed_rev(index: list[dict]) -> dict | None:
    """The latest revision that produced a mixed group (0 < solved < total),
    as that group's ``{rev, run, group, solved, total}``; None if no revision
    has. Revisions only count up, so the highest such rev is the latest."""
    mixed = [g for g in training_groups(index) if 0 < g["solved"] < g["total"]]
    return mixed[-1] if mixed else None


def _copies(lineage: list[dict]) -> dict[int, int]:
    """Revision -> the revision a revert (either route) made it a copy of."""
    return {
        int(e["to_rev"]): int(e["reverted_to"])
        for e in lineage
        if e.get("event") == "fold"
        and e.get("to_rev") is not None
        and "reverted_to" in e
    }


def copy_source(lineage: list[dict], rev: int) -> int:
    """The revision whose package ``rev`` holds: itself, or, for a copy a
    revert made, the revision the chain of copies starts from."""
    copies = _copies(lineage)
    seen = set()
    while rev in copies and rev not in seen:
        seen.add(rev)
        rev = copies[rev]
    return rev


def build_failed_revs(lineage: list[dict]) -> set[int]:
    """Revisions training could not build: each ``build_failed`` event's rev,
    and the revision it was a copy of, since that is the same package."""
    return {
        r
        for e in lineage
        if e.get("event") == "build_failed" and e.get("rev") is not None
        for r in (int(e["rev"]), copy_source(lineage, int(e["rev"])))
    }


def build_revert_target(lineage: list[dict], current_rev: int) -> int:
    """Where a revert signal on ``current_rev`` goes back to: the latest
    earlier revision (r0 or a fold's ``to_rev``) whose package is not known
    to fail its build, counting ``current_rev``'s package as failing; r0 when
    no such revision is left."""
    bad = build_failed_revs(lineage) | {current_rev, copy_source(lineage, current_rev)}
    revs = {0} | {
        int(e["to_rev"])
        for e in lineage
        if e.get("event") == "fold" and e.get("to_rev") is not None
    }
    return max(
        (
            r
            for r in revs
            if r < current_rev and r not in bad and copy_source(lineage, r) not in bad
        ),
        default=0,
    )


def folded_by(lineage: list[dict], rev: int) -> str | None:
    """The rewrite whose fold made ``rev`` (``rewrites/<stamp>--<job>``); None
    for r0 or an unrecorded fold."""
    for e in lineage:
        if e.get("event") == "fold" and e.get("to_rev") == rev and e.get("rewrite"):
            return str(e["rewrite"])
    return None
