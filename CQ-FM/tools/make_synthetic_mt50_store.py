"""Create a tiny deterministic feature store for end-to-end Stage-1 checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "smoke" / "synthetic_mt50_store")
    parser.add_argument("--tasks", type=int, default=5)
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--frames-per-episode", type=int, default=18)
    parser.add_argument("--visual-hidden", type=int, default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000)
    count = args.tasks * args.episodes_per_task * args.frames_per_episode
    arrays = {
        "visual_features": np.zeros((count, args.visual_hidden), np.float16),
        "state": np.zeros((count, 4), np.float32),
        "environment_state": np.zeros((count, 39), np.float32),
        "action": np.zeros((count, 4), np.float32),
        "task_index": np.zeros(count, np.int16),
        "episode_index": np.zeros(count, np.int32),
        "frame_index": np.zeros(count, np.int32),
    }
    visual_map = rng.normal(size=(4, args.visual_hidden)).astype(np.float32) * 0.35
    environment_map = rng.normal(size=(4, 39)).astype(np.float32) * 0.12
    cursor, episode_id = 0, 0
    for task in range(args.tasks):
        task_bias = rng.normal(size=4).astype(np.float32) * 0.15
        for _ in range(args.episodes_per_task):
            state = rng.normal(size=4).astype(np.float32) * 0.1
            environment = rng.normal(size=39).astype(np.float32) * 0.05
            for frame in range(args.frames_per_episode):
                action = np.tanh(0.55 * state + task_bias + rng.normal(size=4) * 0.08).astype(np.float32)
                visual = state @ visual_map + task * 0.02
                arrays["state"][cursor] = state
                arrays["environment_state"][cursor] = environment
                arrays["visual_features"][cursor] = (visual + rng.normal(size=args.visual_hidden) * 0.01).astype(np.float16)
                arrays["action"][cursor] = action
                arrays["task_index"][cursor] = task
                arrays["episode_index"][cursor] = episode_id
                arrays["frame_index"][cursor] = frame
                state = state + 0.045 * action
                environment = environment + action @ environment_map
                cursor += 1
            episode_id += 1
    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value)
    manifest = {
        "schema_version": 1, "complete": True, "num_frames": count,
        "completed_frames": count, "visual_hidden_dim": args.visual_hidden,
        "fps": 80,
        "task_records": [{"task": f"synthetic-task-{index}", "task_index": index} for index in range(args.tasks)],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
