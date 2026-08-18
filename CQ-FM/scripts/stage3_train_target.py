"""Train Stage-3 target consequence predictor g_psi from successful MT50 demos."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "CQ-FM"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "artifacts" / ".matplotlib"))


def _load(name: str):
    path = PROJECT_ROOT / "src" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"cqfm_stage3_{name}", path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


artifacts = _load("artifacts")
models = _load("mt50_consequence")


class ExpertWindowDataset(Dataset):
    def __init__(self, starts, state, action, visual, task, stats, horizon):
        self.starts, self.state, self.action = starts, state, action
        self.visual, self.task, self.stats, self.horizon = visual, task, stats, horizon

    def __len__(self): return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index]); action_indices = start + np.arange(self.horizon)
        return (
            torch.from_numpy((np.asarray(self.state[start], np.float32) - self.stats["state_mean"]) / self.stats["state_std"]),
            torch.from_numpy((np.asarray(self.action[action_indices], np.float32) - self.stats["action_mean"]) / self.stats["action_std"]),
            torch.from_numpy(np.asarray(self.visual[start], np.float32)),
            torch.tensor(int(self.task[start]), dtype=torch.long),
        )


def _split(episode, frame, task, horizon, val_episodes):
    starts = np.arange(len(episode) - horizon, dtype=np.int64)
    starts = starts[(episode[starts] == episode[starts + horizon]) & (frame[starts + horizon] - frame[starts] == horizon)]
    val_ids = []
    for task_id in np.unique(task[starts]):
        ids = np.unique(episode[starts[task[starts] == task_id]])
        val_ids.extend(ids[-min(val_episodes, len(ids)):].tolist())
    mask = np.isin(episode[starts], val_ids)
    return starts[~mask], starts[mask]


def _epoch(consequence, predictor, loader, optimizer, scaler, train, effect_weight, physical_dim):
    predictor.train(train); total = physical_total = visual_total = count = 0.0
    context = torch.enable_grad if train else torch.no_grad
    with context():
        for state, actions, visual, task in tqdm(loader, desc="g_psi train" if train else "g_psi valid", leave=False, dynamic_ncols=True):
            state, actions, visual, task = [value.cuda(non_blocking=True) for value in (state, actions, visual, task)]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                target = consequence(state, actions, visual, task)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = predictor(state, visual, task)
                squared_error = (prediction - target.detach()).square()
                # Eq. (17): ||g_psi(o,l) - sg(E_phi(s,A*))||_W^2.
                # Dividing by the number of elements only fixes the optimizer
                # scale; it does not change the W-weighted minimizer.
                loss = (squared_error * effect_weight).mean()
                physical_mse = squared_error[..., :physical_dim].mean()
                visual_mse = squared_error[..., physical_dim:].mean()
            if train:
                optimizer.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0); scaler.step(optimizer); scaler.update()
            total += float(loss) * state.shape[0]
            physical_total += float(physical_mse) * state.shape[0]
            visual_total += float(visual_mse) * state.shape[0]
            count += state.shape[0]
    denominator = max(count, 1)
    return {
        "weighted_mse": total / denominator,
        "physical_mse": physical_total / denominator,
        "visual_mse": visual_total / denominator,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _target_diagnostics(consequence, predictor, loader, physical_dim):
    totals = {
        "all": {"sum": 0.0, "square": 0.0, "sse": 0.0, "count": 0},
        "physical": {"sum": 0.0, "square": 0.0, "sse": 0.0, "count": 0},
        "visual": {"sum": 0.0, "square": 0.0, "sse": 0.0, "count": 0},
    }
    predictor.eval()
    with torch.no_grad():
        for state, actions, visual, task in tqdm(loader, desc="g_psi diagnostics", leave=False, dynamic_ncols=True):
            state, actions, visual, task = [value.cuda(non_blocking=True) for value in (state, actions, visual, task)]
            with torch.autocast("cuda", dtype=torch.float16):
                true = consequence(state, actions, visual, task).float()
                pred = predictor(state, visual, task).float()
            for name, section in (
                ("all", (..., slice(None))),
                ("physical", (..., slice(0, physical_dim))),
                ("visual", (..., slice(physical_dim, None))),
            ):
                target = true[section]
                estimate = pred[section]
                totals[name]["sum"] += float(target.sum())
                totals[name]["square"] += float(target.square().sum())
                totals[name]["sse"] += float((estimate - target).square().sum())
                totals[name]["count"] += target.numel()
    result = {}
    for name, values in totals.items():
        count = max(values["count"], 1)
        sst = values["square"] - values["sum"] ** 2 / count
        result[f"{name}_mse"] = values["sse"] / count
        result[f"{name}_r2"] = 1.0 - values["sse"] / max(sst, 1e-8)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=PROJECT_ROOT / "artifacts" / "feature_stores" / "metaworld_mt50_smolvla_base")
    parser.add_argument("--run-name", default="mt50_target_full")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--val-episodes-per-task", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--physical-weight", type=float, default=1.0)
    parser.add_argument("--visual-weight", type=float, default=0.5)
    parser.add_argument("--max-train-windows", type=int, default=0)
    parser.add_argument("--max-val-windows", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    if args.physical_weight <= 0 or args.visual_weight <= 0:
        raise ValueError("physical-weight and visual-weight must be positive")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    payload = torch.load(args.stage1, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "cqfm.mt50.stage1.v1": raise ValueError("Invalid Stage-1 checkpoint")
    config = models.MT50ConsequenceConfig(**payload["config"])
    consequence = models.MT50ConsequenceNet(config).cuda().eval(); consequence.load_state_dict(payload["model"]); consequence.requires_grad_(False)
    predictor = models.TargetConsequencePredictor(config).cuda()
    stats = {key: np.asarray(value, np.float32) for key, value in payload["statistics"].items()}
    raw_visual = np.load(args.store / "visual_features.npy", mmap_mode="r")
    pca_mean, pca_components = np.asarray(payload["pca_mean"], np.float32), np.asarray(payload["pca_components"], np.float32)
    visual = np.empty((len(raw_visual), config.visual_dim), dtype=np.float32)
    for position in tqdm(range(0, len(raw_visual), 4096), desc="Stage-3 visual projection", dynamic_ncols=True):
        end = min(position + 4096, len(raw_visual))
        visual[position:end] = (np.asarray(raw_visual[position:end], np.float32) - pca_mean) @ pca_components
    visual = (visual - stats["visual_context_mean"]) / stats["visual_context_std"]
    arrays = {name: np.load(args.store / f"{name}.npy", mmap_mode="r") for name in ("state", "action", "task_index", "episode_index", "frame_index")}
    train_starts, val_starts = _split(arrays["episode_index"], arrays["frame_index"], arrays["task_index"], config.horizon, args.val_episodes_per_task)
    rng = np.random.default_rng(args.seed)
    if args.max_train_windows:
        train_starts = rng.choice(train_starts, min(args.max_train_windows, len(train_starts)), replace=False)
    if args.max_val_windows:
        val_starts = rng.choice(val_starts, min(args.max_val_windows, len(val_starts)), replace=False)
    train_set = ExpertWindowDataset(train_starts, arrays["state"], arrays["action"], visual, arrays["task_index"], stats, config.horizon)
    val_set = ExpertWindowDataset(val_starts, arrays["state"], arrays["action"], visual, arrays["task_index"], stats, config.horizon)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda"); run_dir = artifacts.create_run_dir("stage3", args.run_name)
    last_path, best_path = run_dir / "checkpoints" / "last.pt", run_dir / "checkpoints" / "best.pt"
    stage1_hash = _sha256(args.stage1)
    effect_weight = torch.cat(
        [
            torch.full((config.physical_effect_dim,), args.physical_weight, device="cuda"),
            torch.full((config.visual_dim,), args.visual_weight, device="cuda"),
        ]
    ).reshape(1, 1, -1)
    serializable = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    artifacts.write_json(run_dir / "config.json", serializable)

    history, best, start_epoch = [], math.inf, 1
    if last_path.exists():
        if not args.resume:
            raise FileExistsError(f"Stage-3 run already contains a checkpoint; pass --resume: {last_path}")
        resume = torch.load(last_path, map_location="cpu", weights_only=False)
        if resume.get("schema_version") != "cqfm.mt50.stage3-target.v1" or resume.get("config") != config.to_dict():
            raise ValueError("Incompatible Stage-3 resume checkpoint")
        if resume.get("stage1_sha256") not in (None, stage1_hash):
            raise ValueError("Stage-1 checkpoint changed since the Stage-3 run started")
        predictor.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        history = list(resume.get("history", []))
        best = float(resume.get("best_val_target_mse", math.inf))
        start_epoch = int(resume["epoch"]) + 1
        if "torch_rng_state" in resume:
            torch.set_rng_state(resume["torch_rng_state"])
        if "cuda_rng_state" in resume:
            torch.cuda.set_rng_state_all(resume["cuda_rng_state"])
        if "numpy_rng_state" in resume:
            np.random.set_state(resume["numpy_rng_state"])
        print(f"Resuming g_psi exactly from epoch {start_epoch - 1}/{args.epochs}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = _epoch(
            consequence, predictor, train_loader, optimizer, scaler, True,
            effect_weight, config.physical_effect_dim,
        )
        val_metrics = _epoch(
            consequence, predictor, val_loader, optimizer, scaler, False,
            effect_weight, config.physical_effect_dim,
        ); scheduler.step()
        row = {
            "epoch": epoch,
            "train_target_mse": train_metrics["weighted_mse"],
            "val_target_mse": val_metrics["weighted_mse"],
            "train_physical_mse": train_metrics["physical_mse"],
            "val_physical_mse": val_metrics["physical_mse"],
            "train_visual_mse": train_metrics["visual_mse"],
            "val_visual_mse": val_metrics["visual_mse"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row); artifacts.append_jsonl(run_dir / "logs" / "metrics.jsonl", row); print(json.dumps(row))
        is_best = row["val_target_mse"] < best
        best = min(best, row["val_target_mse"])
        checkpoint = {
            "schema_version": "cqfm.mt50.stage3-target.v1", "model": predictor.state_dict(),
            "config": config.to_dict(), "stage1_checkpoint": str(args.stage1.resolve()),
            "stage1_sha256": stage1_hash,
            "epoch": epoch, "metrics": row, "task_records": payload.get("task_records", []),
            "physical_weight": args.physical_weight, "visual_weight": args.visual_weight,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_val_target_mse": best, "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
            "numpy_rng_state": np.random.get_state(),
        }
        torch.save(checkpoint, last_path)
        if is_best: torch.save(checkpoint, best_path)

    if not best_path.exists():
        raise RuntimeError("Stage-3 training did not produce a best checkpoint")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    predictor.load_state_dict(best_payload["model"])

    import matplotlib.pyplot as plt
    artifacts.paper_style(); figure, axes = plt.subplots(1, 2, figsize=(8.3, 3.3)); epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_target_mse"] for row in history], label="Train", color="#2457A7")
    axes[0].plot(epochs, [row["val_target_mse"] for row in history], label="Validation", color="#D34A24")
    axes[0].set(title=r"Target distillation $\mathcal{L}_g$", xlabel="Epoch", ylabel="MSE"); axes[0].legend()
    state, actions, vis, task = next(iter(val_loader)); state, actions, vis, task = [x.cuda() for x in (state, actions, vis, task)]
    with torch.no_grad(): true = consequence(state, actions, vis, task).float(); pred = predictor(state, vis, task).float()
    true_flat, pred_flat = true.cpu().numpy().reshape(-1), pred.cpu().numpy().reshape(-1)
    choose = np.random.default_rng(args.seed).choice(len(true_flat), min(3000, len(true_flat)), replace=False)
    axes[1].scatter(true_flat[choose], pred_flat[choose], s=8, alpha=0.25, color="#6F4DBF", edgecolors="none")
    lo, hi = np.percentile(true_flat[choose], [1, 99]); axes[1].plot([lo, hi], [lo, hi], "--", color="#D34A24")
    diagnostics = _target_diagnostics(consequence, predictor, val_loader, config.physical_effect_dim)
    r2 = diagnostics["all_r2"]
    axes[1].set(title=f"Successful consequence target, $R^2$={r2:.3f}", xlabel=r"$E_\phi(s,A^*)$", ylabel=r"$g_\psi(o,l)$")
    figure.tight_layout(); artifacts.save_figure(figure, run_dir / "figures" / "stage3_target_training"); plt.close(figure)
    summary = {
        "best_epoch": int(best_payload["epoch"]),
        "best_val_target_mse": float(best_payload["metrics"]["val_target_mse"]),
        "target_r2": float(r2),
        "target_physical_r2": float(diagnostics["physical_r2"]),
        "target_visual_r2": float(diagnostics["visual_r2"]),
        "target_mse": float(diagnostics["all_mse"]),
        "target_physical_mse": float(diagnostics["physical_mse"]),
        "target_visual_mse": float(diagnostics["visual_mse"]),
        "train_windows": len(train_set), "val_windows": len(val_set),
        "physical_weight": args.physical_weight, "visual_weight": args.visual_weight,
        "stage1_sha256": stage1_hash,
    }
    artifacts.write_json(run_dir / "evaluation" / "target_predictor_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
