"""Strictly validate a completed Stage-3 target-predictor run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_models():
    path = REPO_ROOT / "CQ-FM" / "src" / "mt50_consequence.py"
    spec = importlib.util.spec_from_file_location("cqfm_validate_stage3_models", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--expected-epochs", type=int, required=True)
    args = parser.parse_args()

    last_path = args.run / "checkpoints" / "last.pt"
    best_path = args.run / "checkpoints" / "best.pt"
    summary_path = args.run / "evaluation" / "target_predictor_summary.json"
    for path in (last_path, best_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    last = torch.load(last_path, map_location="cpu", weights_only=False)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    if last.get("schema_version") != "cqfm.mt50.stage3-target.v1":
        raise ValueError("Invalid Stage-3 last-checkpoint schema")
    if best.get("schema_version") != "cqfm.mt50.stage3-target.v1":
        raise ValueError("Invalid Stage-3 best-checkpoint schema")
    if int(last.get("epoch", -1)) != args.expected_epochs:
        raise ValueError(f"Stage-3 stopped at epoch {last.get('epoch')}/{args.expected_epochs}")
    expected_hash = _sha256(args.stage1)
    if last.get("stage1_sha256") != expected_hash or best.get("stage1_sha256") != expected_hash:
        raise ValueError("Stage-3 target provenance does not match the formal Stage-1 checkpoint")
    if last.get("config") != best.get("config"):
        raise ValueError("Stage-3 last/best model configurations differ")
    for row in last.get("history", []):
        for key, value in row.items():
            if isinstance(value, (float, int)) and not math.isfinite(float(value)):
                raise ValueError(f"Non-finite Stage-3 metric: {key}={value}")

    models = _load_models()
    config = models.MT50ConsequenceConfig(**best["config"])
    predictor = models.TargetConsequencePredictor(config).eval()
    predictor.load_state_dict(best["model"], strict=True)
    with torch.no_grad():
        output = predictor(
            torch.zeros(2, config.state_dim),
            torch.zeros(2, config.visual_dim),
            torch.tensor([0, min(1, config.num_tasks - 1)]),
        )
    if output.shape != (2, config.horizon, config.effect_dim) or not torch.isfinite(output).all():
        raise ValueError("Stage-3 target predictor failed its finite shape check")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("best_val_target_mse", "target_r2", "target_physical_r2", "target_visual_r2"):
        if key not in summary or not math.isfinite(float(summary[key])):
            raise ValueError(f"Missing/non-finite Stage-3 summary metric: {key}")
    print(
        json.dumps(
            {
                "stage3_target_checkpoint": "PASS",
                "last_epoch": int(last["epoch"]),
                "best_epoch": int(best["epoch"]),
                "best_val_target_mse": summary["best_val_target_mse"],
                "target_r2": summary["target_r2"],
                "target_physical_r2": summary["target_physical_r2"],
                "target_visual_r2": summary["target_visual_r2"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
