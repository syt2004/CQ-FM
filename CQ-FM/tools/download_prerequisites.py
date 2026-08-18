"""Download the released SmolVLA checkpoints required by CQ-FM training."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ROOT = Path(__file__).resolve().parents[2]


def download(repo_id: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {destination}", flush=True)
    snapshot_download(repo_id=repo_id, repo_type="model", local_dir=destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", default="lerobot/smolvla_base")
    parser.add_argument("--metaworld-repo", default="lerobot/smolvla_metaworld")
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    args = parser.parse_args()

    download(args.base_repo, args.checkpoint_root / "smolvla_base")
    download(args.metaworld_repo, args.checkpoint_root / "smolvla_metaworld")
    print("CQFM_PREREQUISITES_COMPLETE", flush=True)
    print("The MT50 dataset is downloaded/resumed automatically by Stage 1.", flush=True)


if __name__ == "__main__":
    main()
