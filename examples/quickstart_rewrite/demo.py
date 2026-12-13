# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline walkthrough of the ArtRL signal -> rewrite -> hot-reload loop."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from art_rl import ArtRL
from tmax import layout

SEED_PATH = Path(__file__).resolve().with_name("tasks.jsonl")

IPV4_R2_TO_R3_DIFF = """--- a/r2/environment/files/analyzer.c
+++ b/r3/environment/files/analyzer.c
-    ip_header_len = get_ipv4_header_len(ip_header);
-    *checksum_valid = verify_ipv4_header_checksum(ip_header, ip_header_len);
+    /* Verify the checksum over what was captured from the IP layer on */
+    *checksum_valid = verify_ipv4_header_checksum(ip_header,
+                                                  packet_len - ETH_HEADER_LEN);
--- a/r2/environment/files/generate_packets.py
+++ b/r3/environment/files/generate_packets.py
+    # Packet 8: IGMP report carrying an IP Router Alert option (RFC 2113),
+    # so the IPv4 header is 24 bytes long
+    payload = bytes([0x16, 0x00, 0xfa, 0x04, 0xe0, 0x00, 0x00, 0xfb])
+    options = bytes([0x94, 0x04, 0x00, 0x00])"""


def _publish_recorded_r3_rewrite(root: Path, signal_path: Path) -> dict[str, Any]:
    """Simulate the async evolver publishing ``r2 -> r3`` into mix v2."""
    lr = layout.Root(root)
    sig = json.loads(signal_path.read_text(encoding="utf-8"))
    live_rows = [json.loads(line) for line in lr.mix.read_live().splitlines() if line]
    updated_rows: list[str] = []
    rewritten_task: dict[str, Any] | None = None
    for row in live_rows:
        if row["task_id"] == sig["task"]:
            md = dict(row.get("metadata") or {})
            md["rev"] = 3
            md["rewritten_from_signal"] = f"{sig['run']}/{sig['task']}--g{sig['group']}"
            row = {
                **row,
                "prompt": (
                    row["prompt"]
                    + "\n\nNote: analyzer.c now forwards all bytes from the IP header "
                    + "onward (packet_len - ETH_HEADER_LEN), and /app/packets/ includes "
                    + "packet8.bin with a 24-byte IPv4 Router Alert header."
                ),
                "metadata": md,
            }
            rewritten_task = row
        updated_rows.append(json.dumps(row, ensure_ascii=False))

    mix_version, _ = lr.mix.publish(updated_rows)
    lr.evolution.ledger.parent.mkdir(parents=True, exist_ok=True)
    with lr.evolution.ledger.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "signal": f"{sig['run']}/{sig['task']}--g{sig['group']}",
                    "task": sig["task"],
                    "direction": sig["direction"],
                    "status": "accepted",
                    "from_rev": sig["rev"],
                    "result_rev": 3,
                    "mix_version": mix_version,
                }
            )
            + "\n"
        )
    assert rewritten_task is not None
    return rewritten_task


def run_demo(root: Path) -> dict[str, Any]:
    """Run one complete ArtRL signal -> rewrite -> hot-reload cycle.

    Args:
        root: Directory where the temporary experiment root is created.

    Returns:
        Summary metrics and artifact paths produced by the walkthrough.
    """
    pool = ArtRL.open(
        root,
        seed_tasks=SEED_PATH,
        run="quickstart-demo",
        purpose="quickstart-ipv4-replay",
        seed=0,
    )
    print(
        f"[1/4] Opened ArtRL pool at {root} (mix v{pool.mix_version}, {len(pool)} tasks)"
    )

    ipv4_task = next(
        t for t in pool.tasks if t["task_id"] == "debugging_20260416_031414_002"
    )
    print(
        f"[2/4] Step N trainer sampled {ipv4_task['task_id']} "
        f"(rev={ipv4_task['metadata']['rev']}) -> reporting 12/12 all-pass group (0 advantage)..."
    )
    sig_path = pool.report(
        ipv4_task,
        rewards=[1.0] * 12,
        traces=[
            f"rollout {i}: fixed RFC 1071 check in /app/checksum.c; 7/7 packets pass"
            for i in range(12)
        ],
        group=11820,
        agent="terminus-2",
    )
    assert sig_path is not None
    print(f"      Emitted signal: {sig_path.relative_to(pool.root.path)}")

    print(
        "[3/4] Evolver applies recorded r2 -> r3 rewrite (drops pre-sliced IHL + adds packet8.bin):"
    )
    for line in IPV4_R2_TO_R3_DIFF.splitlines():
        print(f"      {line}")
    rewritten_task = _publish_recorded_r3_rewrite(root, sig_path)

    pool.sample(len(pool), reload=True)
    reloaded = next(
        t for t in pool.tasks if t["task_id"] == "debugging_20260416_031414_002"
    )
    assert pool.mix_version == 2
    assert reloaded["metadata"]["rev"] == 3

    # Post-rewrite rollouts in recorded group 13446 dropped to 10/12 solved (mixed -> gradient).
    follow_rewards = [1.0] * 10 + [0.0] * 2
    follow_sig = pool.report(
        reloaded, rewards=follow_rewards, group=13446, agent="terminus-2"
    )
    assert follow_sig is None
    print(
        f"[4/4] Trainer hot-reloaded mix v{pool.mix_version} "
        f"({reloaded['task_id']} rev={reloaded['metadata']['rev']}) -> "
        f"post-rewrite 10/12 mixed group (returns {follow_sig}; carries RL gradient)."
    )
    return {
        "root": str(root),
        "signal_path": str(sig_path),
        "initial_mix_version": 1,
        "reloaded_mix_version": pool.mix_version,
        "rewritten_rev": rewritten_task["metadata"]["rev"],
        "post_rewrite_signal": follow_sig,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Experiment root path (defaults to an auto-cleaned temp dir).",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the temporary directory when --root is not provided.",
    )
    args = parser.parse_args()
    if args.root is not None:
        run_demo(args.root)
        return 0
    if args.keep:
        tmp = Path(tempfile.mkdtemp(prefix="artrl-quickstart-"))
        run_demo(tmp)
        print(f"Kept generated files at {tmp}")
        return 0
    with tempfile.TemporaryDirectory(prefix="artrl-quickstart-") as tmp:
        run_demo(Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
