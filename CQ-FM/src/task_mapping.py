"""Resolve Meta-World environment names to the MT50 dataset task embedding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def resolve_mt50_task_id(task_name: str, env_config_path: Path, manifest_path: Path) -> int:
    """Map through the language description used to build dataset task IDs.

    Meta-World's alphabetical environment index is not the task index stored in
    ``lerobot/metaworld_mt50``.  In addition, that dataset has 49 unique
    language records because two push environments share one instruction.
    The description is therefore the only authoritative bridge.
    """
    env_config = json.loads(env_config_path.read_text(encoding="utf-8"))
    descriptions = env_config.get("TASK_DESCRIPTIONS", {})
    if task_name not in descriptions:
        raise KeyError(f"Unknown Meta-World task: {task_name}")

    description = descriptions[task_name]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [
        int(record["task_index"])
        for record in manifest.get("task_records", [])
        if record.get("task") == description
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one MT50 task record for {task_name!r} / {description!r}; "
            f"found {matches}"
        )
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--env-config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(resolve_mt50_task_id(args.task, args.env_config, args.manifest))


if __name__ == "__main__":
    main()
