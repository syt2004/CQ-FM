"""Reproducible run directories and paper-style plotting defaults for CQ-FM."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "runs"


def create_run_dir(stage: str, name: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ARTIFACT_ROOT / stage / (name or f"run_{stamp}")
    for child in (
        "checkpoints",
        "logs",
        "curves",
        "diagnostics",
        "figures",
        "evaluation",
        "videos",
    ):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def paper_style() -> None:
    """Set a white-background, vector-friendly matplotlib style."""
    import matplotlib as mpl

    # All CQ-FM figures are generated from terminal jobs on Windows.  Forcing
    # the non-interactive backend avoids a Tcl/Tk dependency and keeps plotting
    # deterministic on headless evaluation workers.
    mpl.use("Agg", force=True)

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def save_figure(figure: Any, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
