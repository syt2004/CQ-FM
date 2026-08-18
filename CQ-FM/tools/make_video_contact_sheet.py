"""Create a white-background, paper-ready contact sheet from rollout videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_frame(video: Path, fraction: float):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    frame_count = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    index = min(round(fraction * (frame_count - 1)), frame_count - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {index} from: {video}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), index, frame_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", nargs=2, action="append", metavar=("LABEL", "VIDEO"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="CQ-FM Stage-3 paired rollout inspection")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 0.98])
    args = parser.parse_args()

    rows = [(label, Path(video)) for label, video in args.row]
    for _, video in rows:
        if not video.is_file():
            raise FileNotFoundError(video)

    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(
        len(rows), len(args.fractions),
        figsize=(3.0 * len(args.fractions), 2.7 * len(rows)),
        squeeze=False,
        facecolor="white",
    )
    for row_index, (label, video) in enumerate(rows):
        for column_index, fraction in enumerate(args.fractions):
            frame, frame_index, frame_count = read_frame(video, fraction)
            axis = axes[row_index, column_index]
            axis.imshow(frame)
            axis.set_xticks([])
            axis.set_yticks([])
            if column_index == 0:
                axis.text(
                    0.02, 0.96, label, transform=axis.transAxes,
                    ha="left", va="top", fontsize=9, fontweight="bold", color="black",
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 2.0},
                )
            if row_index == 0:
                axis.set_title(f"{fraction * 100:.0f}% trajectory", fontsize=10)
            axis.text(
                0.98, 0.03, f"{frame_index + 1}/{frame_count}", transform=axis.transAxes,
                ha="right", va="bottom", fontsize=8, color="black",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
            )
            for spine in axis.spines.values():
                spine.set_color("#d0d0d0")
                spine.set_linewidth(0.8)

    fig.suptitle(args.title, fontsize=16, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.02, 0.01, 1.0, 0.97))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white", bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
