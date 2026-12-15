# Task preprocessing

The default [configuration](seeds.json) uses a screened subset of 1,235
CalibForge tasks. It pins `data/tasks.parquet` and `data/tasks.tar` to one
commit of `ArtRL/calibforge-partial`. The default build needs no login.
To use another source, supply a custom configuration or a prepared directory.

## Build and verify a mix

Run from the root of a clean, committed checkout with the project Python
environment. The build requires `pyarrow` and `huggingface-hub`.

```bash
python evolve/preprocessing.py build --config evolve/seeds.json --out ./data/prepared
```

The last line is a JSON string containing the path to
`data/prepared/mixes/<sha256>`. The directory contains `mix.jsonl`,
`sources/`, the configuration and the manifest. Keep this directory in place
while an experiment uses its source links. Pass its path to
`tmax/new_root.py --prepared-dir DIR` or
[`repro_9b.sh --prepared-dir DIR`](../tmax/runbook/REPRO_9B.md).

The builder checks that both files exist at the requested commit, verifies
available Hub checksums and compares package IDs with the metadata. For
each task it hashes the original package files in sorted path order and
checks `task_content_sha256` before writing the recorded actions from
`solution` to `solution/gpt6_actions.json`. The original archive supplies the
Dockerfiles, test fixtures and verifier dependencies. Replacing it with raw
upstream task directories can change the grading environment.

The prepared rows carry the recorded CPU, memory, disk and verifier timeout
settings. The launcher checks the default mix against a digest of the
corresponding reference rows, ignoring row order and source labels. The
digest covers those rows only. It does not certify the training history.
Logs and per-task checkpoints live in `data/prepared/work/<input-key>/`.
Rebuilding rechecks the original packages before reusing checkpoints.

## Other inputs

For a different snapshot, copy `seeds.json` and set `repo`, a full 40-character
`revision`, `metadata` and `archives`. Pass the file to the builder with
`--config` or to the launcher with `--seed-config`. Set `count` to a positive
integer to sample a deterministic subset, or leave it null for all rows.
The `exclude`, `skip_unsolved` and `skip_unpackable` options log skipped IDs.

```json
{
  "name": "custom-source",
  "repo": "<org>/<dataset>",
  "revision": "<full-40-character-commit>",
  "adapter": "swe_peaks",
  "metadata": "metadata/tasks.parquet",
  "archives": ["data/tasks-00000.tar"],
  "count": null
}
```

The `swe_peaks` adapter adds 30% headroom to measured RAM and disk peaks.
The `tmax_reaudit` adapter uses published allocations directly.
If the snapshot supplies `metadata/cache_manifest.jsonl`, the builder
verifies the listed cache archives at the same commit and prepares the
Dockerfiles that require them.

For training rows alone, `python -m tmax.prepare_tmax_reaudit_data` accepts
local `--parquet` and `--tar` paths or a Hub revision. It verifies the paired
layout as well as legacy three-file snapshots. When a paired action table
omits both archive-location columns, the reader uses `tasks/<task_id>/`
inside `data/tasks.tar` and verifies each package digest.
