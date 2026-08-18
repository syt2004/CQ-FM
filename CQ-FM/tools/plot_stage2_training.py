"""Render local LeRobot Stage-2 JSONL metrics as white-background paper figures."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cqfm_plot_artifacts", PROJECT_ROOT / "src" / "artifacts.py")
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)


def _read(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    rows = _read(args.run / "metrics" / "train.jsonl")
    if not rows:
        raise RuntimeError(f"No training metrics under {args.run}")
    module.paper_style()
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.35))
    steps = [row["steps"] for row in rows]
    axes[0].plot(steps, [row.get("loss", float("nan")) for row in rows], color="#2457A7", label="Total")
    if "cq_loss" in rows[-1]:
        axes[0].plot(steps, [row.get("cq_loss", float("nan")) for row in rows], color="#D34A24", label="CQ")
    axes[0].set(title="Stage-2 objectives", xlabel="Micro-step", ylabel="Loss"); axes[0].legend()
    axes[1].plot(steps, [row.get("cq_rayleigh", float("nan")) for row in rows], color="#6F4DBF")
    axes[1].set(title="Pulled-back Rayleigh quotient", xlabel="Micro-step", ylabel="Rayleigh quotient")
    axes[2].plot(steps, [row.get("lr", float("nan")) for row in rows], color="#168C78", label="Learning rate")
    if "gpu_mem_gb" in rows[-1]:
        twin = axes[2].twinx(); twin.plot(steps, [row.get("gpu_mem_gb", float("nan")) for row in rows], "--", color="#D34A24", label="GPU GB"); twin.set_ylabel("GPU memory (GB)")
    axes[2].set(title="Optimization and system load", xlabel="Micro-step", ylabel="Learning rate")
    figure.tight_layout()
    output = args.run / "figures" / "stage2_training_curves"
    module.save_figure(figure, output); plt.close(figure)
    print(output.with_suffix(".png").resolve())


if __name__ == "__main__":
    main()
