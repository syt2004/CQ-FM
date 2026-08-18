"""Summarize the three-arm CQ-FM checkpoint screening protocol."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


os.environ.setdefault("MPLBACKEND", "Agg")

BASE_METHODS = (
    ("smolvla_official", "SmolVLA (official)"),
    ("cqfm_stage2", "CQ-FM Stage 2"),
    ("cqfm_stage2_stage3", "CQ-FM Stage 2+3"),
)
OPTIONAL_METHOD = ("smolvla_stage3", "SmolVLA + CQ-FM Stage 3")


def _metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return payload["per_task"][0]["metrics"]


def _mean(values: list[float | bool]) -> float:
    return float(np.asarray(values, dtype=float).mean())


def _stage3_mean(records: list[dict]) -> dict[str, float]:
    records = [record for record in records if record]
    if not records:
        return {}
    result: dict[str, float] = {}
    keys = set().union(*(record.keys() for record in records)) - {"num_replans"}
    for key in keys:
        weighted = [
            (float(record[key]), int(record.get("num_replans", 1)))
            for record in records
            if key in record
        ]
        if weighted:
            result[key] = sum(value * weight for value, weight in weighted) / max(
                sum(weight for _, weight in weighted), 1
            )
    result["num_replans"] = float(sum(int(record.get("num_replans", 0)) for record in records))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()

    protocol = json.loads((args.root / "protocol.json").read_text(encoding="utf-8-sig"))
    methods = list(BASE_METHODS)
    optional_complete = all(
        (args.root / task / OPTIONAL_METHOD[0] / "eval_info.json").is_file() for task in args.tasks
    )
    if optional_complete:
        methods.append(OPTIONAL_METHOD)
    rows: list[dict] = []
    episodes: list[dict] = []
    for task in args.tasks:
        loaded = {key: _metrics(args.root / task / key / "eval_info.json") for key, _ in methods}
        counts = {len(metrics["successes"]) for metrics in loaded.values()}
        if counts != {protocol["episodes_per_task"]}:
            raise ValueError(f"Episode-count mismatch for {task}: {counts}")
        row: dict = {"task": task, "episodes": protocol["episodes_per_task"]}
        for key, _ in methods:
            metrics = loaded[key]
            row[f"{key}_success_percent"] = 100.0 * _mean(metrics["successes"])
            row[f"{key}_mean_max_reward"] = _mean(metrics["max_rewards"])
            row[f"{key}_mean_jerk_rms"] = _mean(metrics["jerk_rms"])
            row[f"{key}_safe"] = bool(
                not any(metrics.get("flying_failures", []))
                and max(metrics.get("action_bound_violation_rates", [0.0])) == 0.0
                and max(metrics.get("nonfinite_rates", [0.0])) == 0.0
            )
        row["stage2_success_delta_pp"] = (
            row["cqfm_stage2_success_percent"] - row["smolvla_official_success_percent"]
        )
        row["closed_loop_success_delta_pp"] = (
            row["cqfm_stage2_stage3_success_percent"] - row["smolvla_official_success_percent"]
        )
        if optional_complete:
            row["direct_stage3_success_delta_pp"] = (
                row["smolvla_stage3_success_percent"] - row["smolvla_official_success_percent"]
            )
        diagnostics = _stage3_mean(loaded["cqfm_stage2_stage3"].get("stage3_per_episode", []))
        row["stage3_gate_acceptance_percent"] = 100.0 * diagnostics.get("gate_acceptance_fraction", 0.0)
        row["stage3_mean_correction_norm"] = diagnostics.get("correction_norm", 0.0)
        rows.append(row)

        for episode_index in range(protocol["episodes_per_task"]):
            record: dict = {"task": task, "seed": protocol["seed"] + episode_index}
            for key, _ in methods:
                metrics = loaded[key]
                record[f"{key}_success"] = bool(metrics["successes"][episode_index])
                record[f"{key}_max_reward"] = float(metrics["max_rewards"][episode_index])
                record[f"{key}_jerk_rms"] = float(metrics["jerk_rms"][episode_index])
                record[f"{key}_video"] = metrics["video_paths"][episode_index]
            episodes.append(record)

    macro = {}
    for key, _ in methods:
        macro[f"{key}_success_percent"] = float(np.mean([row[f"{key}_success_percent"] for row in rows]))
        macro[f"{key}_mean_max_reward"] = float(np.mean([row[f"{key}_mean_max_reward"] for row in rows]))
        macro[f"{key}_mean_jerk_rms"] = float(np.mean([row[f"{key}_mean_jerk_rms"] for row in rows]))
    macro["all_rollouts_safe"] = all(row[f"{key}_safe"] for row in rows for key, _ in methods)
    macro["closed_loop_success_delta_pp"] = (
        macro["cqfm_stage2_stage3_success_percent"] - macro["smolvla_official_success_percent"]
    )
    if optional_complete:
        macro["direct_stage3_success_delta_pp"] = (
            macro["smolvla_stage3_success_percent"] - macro["smolvla_official_success_percent"]
        )

    summary = {
        "protocol": protocol,
        "tasks": rows,
        "macro": macro,
        "claim_audit": {
            "status": "screening_only_not_sota_evidence",
            "reason": "CQ-FM starts from the official 5k checkpoint and receives extra adaptation updates.",
            "next_requirement": "Repeat the winning configuration with an equal-update control and multiple independent seeds.",
        },
        "episodes": episodes,
    }
    (args.root / "screening_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.root / "screening_table.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    labels = [task.replace("-v3", "").replace("-", " ").title() for task in args.tasks]
    x = np.arange(len(labels))
    width = 0.78 / len(methods)
    colors = ("#AAB4C3", "#4B83C6", "#174A8B", "#D8872F")
    figure, axes = plt.subplots(1, 4, figsize=(14.0, 3.35))
    for method_index, ((key, label), color) in enumerate(zip(methods, colors, strict=False)):
        offset = (method_index - (len(methods) - 1) / 2) * width
        axes[0].bar(x + offset, [row[f"{key}_success_percent"] for row in rows], width, label=label, color=color)
        axes[1].bar(x + offset, [row[f"{key}_mean_max_reward"] for row in rows], width, color=color)
        axes[2].bar(x + offset, [row[f"{key}_mean_jerk_rms"] for row in rows], width, color=color)
    axes[0].set(title="Task success", ylabel="Success (%)", ylim=(0, 108))
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].set(title="Episode progress", ylabel="Mean max reward")
    axes[2].set(title="Control smoothness", ylabel="Jerk RMS (lower is better)")
    axes[3].bar(x, [row["stage3_gate_acceptance_percent"] for row in rows], color="#D8872F")
    axes[3].set(title="Selective corrections", ylabel="Accepted replans (%)", ylim=(0, 100))
    for axis in axes:
        axis.set_xticks(x, labels, rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(
        f"CQ-FM checkpoint screen: h={protocol['execution_horizon']}, "
        f"official 5k + {protocol['cqfm_adaptation_updates']} adaptation updates",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(args.root / "cqfm_stable_screen.png", dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(args.root / "cqfm_stable_screen.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(json.dumps({"tasks": rows, "macro": macro, "claim_audit": summary["claim_audit"]}, indent=2))


if __name__ == "__main__":
    main()
