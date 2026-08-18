"""Anchor CQ-FM specialization to the released MT50 SmolVLA policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets" / "metaworld_mt50")
    parser.add_argument("--skeleton", type=Path, default=REPO_ROOT / "checkpoints" / "smolvla_base")
    parser.add_argument("--anchor", type=Path, default=REPO_ROOT / "checkpoints" / "smolvla_metaworld")
    parser.add_argument(
        "--visual-adapter", type=Path,
        default=REPO_ROOT / "CQ-FM" / "artifacts" / "stage3_visual_adapter" / "mt50_smolvla_official_to_stage1.pt",
    )
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "CQ-FM" / "artifacts" / "stage2_init" / "mt50_cqfm_stable",
    )
    parser.add_argument("--cq-weight", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.cq_weight <= 0.05:
        raise ValueError("Stable CQ weight must be in (0, 0.05]")
    required = (
        args.stage1, args.skeleton / "config.json", args.skeleton / "model.safetensors",
        args.anchor / "model.safetensors", args.visual_adapter, args.dataset_root / "meta" / "info.json",
        args.dataset_root / "meta" / "stats.json",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    torch = __import__("torch")
    stage1 = torch.load(args.stage1, map_location="cpu", weights_only=False)
    if stage1.get("schema_version") != "cqfm.mt50.stage1.v1":
        raise ValueError("Stage-1 checkpoint schema is not cqfm.mt50.stage1.v1")
    adapter = torch.load(args.visual_adapter, map_location="cpu", weights_only=False)
    if adapter.get("schema_version") != "cqfm.stage3-visual-adapter.v1":
        raise ValueError("Invalid stable Stage-2 visual adapter")
    anchor_sha256 = _sha256(args.anchor / "model.safetensors")
    if adapter.get("policy_sha256") != anchor_sha256:
        raise ValueError("Stable Stage-2 visual adapter was not calibrated for the anchor policy")
    info = json.loads((args.dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((args.dataset_root / "meta" / "stats.json").read_text(encoding="utf-8"))
    config = json.loads((args.skeleton / "config.json").read_text(encoding="utf-8"))
    image_key = next(key for key in info["features"] if key.startswith("observation.image"))
    state_dim = int(info["features"]["observation.state"]["shape"][0])
    action_dim = int(info["features"]["action"]["shape"][0])
    if (state_dim, action_dim) != (4, 4):
        raise ValueError(f"Expected MT50 state/action 4/4, got {state_dim}/{action_dim}")

    config.update({
        "pretrained_path": str(args.anchor.resolve()),
        "push_to_hub": False, "repo_id": None,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [state_dim]},
            image_key: {"type": "VISUAL", "shape": info["features"][image_key]["shape"]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [action_dim]}},
        # Preserve the released policy representation and specialize only its
        # action expert/projections under the frozen consequence metric.
        "freeze_vision_encoder": True,
        "train_expert_only": True,
        "train_state_proj": False,
        "optimizer_lr": 1e-5,
        "scheduler_warmup_steps": 50,
        "scheduler_decay_steps": 500,
        "scheduler_decay_lr": 1e-6,
        "chunk_size": 50, "n_action_steps": 50,
        "cq_enabled": True,
        "cq_checkpoint": str(args.stage1.resolve()),
        "cq_task_name": None,
        "cq_weight": args.cq_weight,
        "cq_horizon_steps": int(stage1["config"]["horizon"]),
        "cq_eps": 1e-6,
        "cq_policy_action_mean": stats["action"]["mean"][:action_dim],
        "cq_policy_action_std": stats["action"]["std"][:action_dim],
        "cq_policy_state_mean": stats["observation.state"]["mean"][:state_dim],
        "cq_policy_state_std": stats["observation.state"]["std"][:state_dim],
        "cq_visual_adapter_checkpoint": str(args.visual_adapter.resolve()),
    })
    args.output.mkdir(parents=True, exist_ok=True)
    # The base skeleton has the direct MT50 observation processors.  Reuse
    # those, but load the already capable released MT50 policy parameters.
    for source in args.skeleton.iterdir():
        if source.is_file() and source.name not in {"config.json", "model.safetensors", "train_config.json"}:
            _link_or_copy(source, args.output / source.name)
    _link_or_copy(args.anchor / "model.safetensors", args.output / "model.safetensors")
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    contract = {
        "schema_version": "cqfm.mt50.stage2-stable-init.v1",
        "anchor": str(args.anchor.resolve()),
        "anchor_sha256": anchor_sha256,
        "stage1": str(args.stage1.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "cq_weight": args.cq_weight,
        "trainable_scope": "action expert and projections; vision/VLM/state projection frozen",
        "gradient_contract": "CQ gradient acts through action point/error only",
        "visual_adapter": str(args.visual_adapter.resolve()),
        "visual_adapter_validation_r2": adapter["metrics"]["validation_r2"],
        "adaptation_optimizer_updates": 500,
        "effective_batch": 32,
        "seed": 1000,
    }
    (args.output / "cqfm_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
