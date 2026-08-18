"""Fail-fast validation for a formal Stage-1 checkpoint and its evidence bundle."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cqfm_validate_mt50", PROJECT_ROOT / "src" / "mt50_consequence.py")
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--allow-underfit", action="store_true")
    args = parser.parse_args()
    checkpoint = args.run / "checkpoints" / "best.pt"
    summary_path = args.run / "evaluation" / "summary.json"
    required = [
        checkpoint, args.run / "checkpoints" / "last.pt", summary_path,
        args.run / "curves" / "stage1_training_curves.png",
        args.run / "curves" / "stage1_training_curves.pdf",
        args.run / "diagnostics" / "stage1_consequence_diagnostics.png",
        args.run / "diagnostics" / "stage1_consequence_diagnostics.pdf",
        args.run / "logs" / "metrics.jsonl",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing: raise FileNotFoundError(f"Incomplete Stage-1 evidence bundle: {missing}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "cqfm.mt50.stage1.v1": raise ValueError("Wrong Stage-1 schema")
    config = module.MT50ConsequenceConfig(**payload["config"])
    model = module.MT50ConsequenceNet(config).eval(); model.load_state_dict(payload["model"], strict=True)
    state, action = torch.randn(2, config.state_dim), torch.randn(2, config.horizon, config.action_dim)
    visual, task = torch.randn(2, config.visual_dim), torch.tensor([0, config.num_tasks - 1])
    effect = model(state, action, visual, task)
    _, tangent = torch.func.jvp(lambda value: model(state, value, visual, task), (action,), (torch.randn_like(action),))
    if effect.shape != (2, config.horizon, config.effect_dim) or not torch.isfinite(tangent).all():
        raise RuntimeError("Stage-1 forward/JVP contract failed")
    summary = json.loads(summary_path.read_text(encoding="utf-8")); diagnostics = summary["diagnostics"]
    if not args.allow_underfit and diagnostics["physical_mse"] >= diagnostics["no_action_mse"]:
        raise RuntimeError("Stage-1 does not beat the no-action consequence baseline")
    print(json.dumps({"status": "STAGE1_VALID", **summary}, indent=2))


if __name__ == "__main__": main()
