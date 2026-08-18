"""Interpolate a CQ-FM policy back toward its released SmolVLA anchor."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    anchor_model = args.anchor / "model.safetensors"
    adapted_model = args.adapted / "model.safetensors"
    for path in (anchor_model, adapted_model, args.adapted / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(args.output)

    anchor = load_file(str(anchor_model), device="cpu")
    adapted = load_file(str(adapted_model), device="cpu")
    if not set(anchor).issubset(adapted):
        missing = sorted(set(anchor) - set(adapted))
        raise ValueError(f"Adapted checkpoint is missing {len(missing)} anchor tensors")

    output_tensors: dict[str, torch.Tensor] = {}
    changed_tensors = 0
    changed_parameters = 0
    delta_sq = 0.0
    anchor_sq = 0.0
    for name, adapted_tensor in adapted.items():
        if name not in anchor:
            output_tensors[name] = adapted_tensor
            continue
        anchor_tensor = anchor[name]
        if anchor_tensor.shape != adapted_tensor.shape:
            raise ValueError(f"Shape mismatch for {name}: {anchor_tensor.shape} vs {adapted_tensor.shape}")
        delta = adapted_tensor.float() - anchor_tensor.float()
        if torch.count_nonzero(delta).item():
            changed_tensors += 1
            changed_parameters += delta.numel()
            delta_sq += float(delta.square().sum())
            anchor_sq += float(anchor_tensor.float().square().sum())
            blended = anchor_tensor.float().add_(delta, alpha=args.alpha).to(adapted_tensor.dtype)
            output_tensors[name] = blended.contiguous()
        else:
            output_tensors[name] = anchor_tensor

    args.output.mkdir(parents=True)
    with safe_open(str(adapted_model), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    save_file(output_tensors, str(args.output / "model.safetensors"), metadata=metadata)
    for source in args.adapted.iterdir():
        if source.name in {"model.safetensors", "config.json", "train_config.json"}:
            continue
        if source.is_dir():
            shutil.copytree(source, args.output / source.name)
        elif source.is_file():
            shutil.copy2(source, args.output / source.name)

    config = json.loads((args.adapted / "config.json").read_text(encoding="utf-8"))
    config["pretrained_path"] = str(args.output.resolve())
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if (args.adapted / "train_config.json").is_file():
        shutil.copy2(args.adapted / "train_config.json", args.output / "train_config.json")
    contract = {
        "schema_version": "cqfm.stage2-interpolation.v1",
        "formula": "theta_alpha = theta_anchor + alpha * (theta_adapted - theta_anchor)",
        "alpha": args.alpha,
        "anchor": str(args.anchor.resolve()),
        "anchor_sha256": _sha256(anchor_model),
        "adapted": str(args.adapted.resolve()),
        "adapted_sha256": _sha256(adapted_model),
        "changed_tensors": changed_tensors,
        "changed_parameters": changed_parameters,
        "full_update_relative_l2": (delta_sq / max(anchor_sq, 1e-24)) ** 0.5,
        "note": "No optimization was run; auxiliary CQ/Stage-3 tensors are copied from the adapted checkpoint.",
    }
    (args.output / "interpolation_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), **contract}, indent=2))


if __name__ == "__main__":
    main()
