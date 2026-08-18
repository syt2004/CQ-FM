"""Train the full Stage-1 multi-task consequence model and create paper artifacts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "CQ-FM"
SOURCE_ROOT = PROJECT_ROOT / "src"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "artifacts" / ".matplotlib"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cqfm_stage1_{name}", SOURCE_ROOT / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


artifacts = _load("artifacts")
consequence_module = _load("mt50_consequence")


def _safe_std(value: np.ndarray) -> np.ndarray:
    return np.maximum(value.astype(np.float32), 1e-5)


def _window_starts(episode: np.ndarray, frame: np.ndarray, horizon: int) -> np.ndarray:
    starts = np.arange(len(episode) - horizon, dtype=np.int64)
    valid = (episode[starts] == episode[starts + horizon]) & (
        frame[starts + horizon] - frame[starts] == horizon
    )
    return starts[valid]


def _split_by_episode(starts: np.ndarray, episode: np.ndarray, task: np.ndarray, val_episodes: int):
    val_ids: set[int] = set()
    for task_id in np.unique(task[starts]):
        episodes = np.unique(episode[starts[task[starts] == task_id]])
        val_ids.update(int(value) for value in episodes[-min(val_episodes, len(episodes)) :])
    in_val = np.isin(episode[starts], np.fromiter(val_ids, dtype=np.int32))
    return starts[~in_val], starts[in_val], sorted(val_ids)


def _fit_pca(features: np.ndarray, train_starts: np.ndarray, dim: int, sample_count: int, seed: int):
    rng = np.random.default_rng(seed)
    selected = rng.choice(train_starts, size=min(sample_count, len(train_starts)), replace=False)
    values = torch.from_numpy(np.asarray(features[selected], dtype=np.float32)).cuda()
    mean = values.mean(dim=0)
    values = values - mean
    _, _, components = torch.pca_lowrank(values, q=dim, center=False, niter=5)
    return mean.cpu().numpy(), components.cpu().numpy()


def _project_features(features: np.ndarray, mean: np.ndarray, components: np.ndarray, output: Path):
    projected = np.lib.format.open_memmap(
        output, mode="w+", dtype="float32", shape=(len(features), components.shape[1])
    )
    for start in tqdm(range(0, len(features), 4096), desc="PCA projection", dynamic_ncols=True):
        end = min(start + 4096, len(features))
        projected[start:end] = (np.asarray(features[start:end], dtype=np.float32) - mean) @ components
    projected.flush()
    return projected


def _sequence_stats(
    starts: np.ndarray,
    action: np.ndarray,
    environment: np.ndarray,
    visual: np.ndarray,
    horizon: int,
) -> dict[str, np.ndarray]:
    effect_offsets = np.arange(1, horizon + 1, dtype=np.int64)
    action_offsets = np.arange(0, horizon, dtype=np.int64)
    sums = {"action": np.zeros(action.shape[1]), "physical": np.zeros(environment.shape[1]), "visual": np.zeros(visual.shape[1])}
    squares = {key: np.zeros_like(value) for key, value in sums.items()}
    counts = {key: 0 for key in sums}
    for position in tqdm(range(0, len(starts), 4096), desc="Target statistics", dynamic_ncols=True):
        current = starts[position : position + 4096]
        future = current[:, None] + effect_offsets[None, :]
        action_indices = current[:, None] + action_offsets[None, :]
        values = {
            "action": np.asarray(action[action_indices], dtype=np.float64),
            "physical": np.asarray(environment[future], dtype=np.float64) - np.asarray(environment[current], dtype=np.float64)[:, None],
            "visual": np.asarray(visual[future], dtype=np.float64) - np.asarray(visual[current], dtype=np.float64)[:, None],
        }
        for key, value in values.items():
            sums[key] += value.sum(axis=(0, 1))
            squares[key] += np.square(value).sum(axis=(0, 1))
            counts[key] += value.shape[0] * value.shape[1]
    result = {}
    for key in sums:
        result[f"{key}_mean"] = (sums[key] / counts[key]).astype(np.float32)
        variance = squares[key] / counts[key] - np.square(result[f"{key}_mean"])
        result[f"{key}_std"] = _safe_std(np.sqrt(np.maximum(variance, 0.0)))
    return result


class WindowDataset(Dataset):
    def __init__(
        self, starts, state, action, environment, visual_context, visual_target,
        task, statistics, horizon,
    ):
        self.starts = starts
        self.state = state
        self.action = action
        self.environment = environment
        self.visual_context = visual_context
        self.visual_target = visual_target
        self.task = task
        self.stats = statistics
        self.horizon = horizon

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        future = start + np.arange(1, self.horizon + 1)
        action_indices = start + np.arange(0, self.horizon)
        state = np.asarray(self.state[start], dtype=np.float32)
        actions = (np.asarray(self.action[action_indices], dtype=np.float32) - self.stats["action_mean"]) / self.stats["action_std"]
        physical = np.asarray(self.environment[future], dtype=np.float32) - np.asarray(self.environment[start], dtype=np.float32)
        visual_delta = np.asarray(self.visual_target[future], dtype=np.float32) - np.asarray(self.visual_target[start], dtype=np.float32)
        target = np.concatenate(
            [
                (physical - self.stats["physical_mean"]) / self.stats["physical_std"],
                (visual_delta - self.stats["visual_mean"]) / self.stats["visual_std"],
            ],
            axis=-1,
        )
        return (
            torch.from_numpy(state),
            torch.from_numpy(actions),
            torch.from_numpy(np.asarray(self.visual_context[start], dtype=np.float32)),
            torch.tensor(int(self.task[start]), dtype=torch.long),
            torch.from_numpy(target),
        )


def _run_epoch(model, loader, optimizer, scaler, device, physical_dim, train, max_batches=0):
    model.train(train)
    totals = {"loss": 0.0, "physical": 0.0, "visual": 0.0, "count": 0}
    context = torch.enable_grad if train else torch.no_grad
    iterator = tqdm(loader, desc="train" if train else "valid", leave=False, dynamic_ncols=True)
    with context():
        for batch_index, batch in enumerate(iterator):
            if max_batches and batch_index >= max_batches:
                break
            state, actions, visual, task, target = [item.to(device, non_blocking=True) for item in batch]
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(state, actions, visual, task)
                physical_loss = F.smooth_l1_loss(prediction[..., :physical_dim], target[..., :physical_dim])
                visual_loss = F.smooth_l1_loss(prediction[..., physical_dim:], target[..., physical_dim:])
                loss = physical_loss + 0.5 * visual_loss
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            size = state.shape[0]
            totals["count"] += size
            totals["loss"] += float(loss) * size
            totals["physical"] += float(physical_loss) * size
            totals["visual"] += float(visual_loss) * size
            iterator.set_postfix(loss=f"{float(loss):.4f}")
    return {key: value / max(totals["count"], 1) for key, value in totals.items() if key != "count"}


def _diagnostics(model, loader, stats, run_dir, device, physical_dim):
    import matplotlib.pyplot as plt

    model.eval()
    batch = next(iter(loader))
    state, actions, visual, task, target = [item.to(device) for item in batch]
    keep = min(192, state.shape[0])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        prediction = model(state[:keep], actions[:keep], visual[:keep], task[:keep]).float()
    target = target[:keep].float()
    pred_physical = prediction[..., :physical_dim] * torch.as_tensor(stats["physical_std"], device=device) + torch.as_tensor(stats["physical_mean"], device=device)
    true_physical = target[..., :physical_dim] * torch.as_tensor(stats["physical_std"], device=device) + torch.as_tensor(stats["physical_mean"], device=device)
    ss_res = (pred_physical - true_physical).square().sum()
    ss_tot = (true_physical - true_physical.mean(dim=(0, 1), keepdim=True)).square().sum().clamp_min(1e-8)
    physical_r2 = float(1.0 - ss_res / ss_tot)
    no_action_mse = float(true_physical.square().mean())
    model_mse = float((pred_physical - true_physical).square().mean())

    fixed_state, fixed_visual, fixed_task = state[:1], visual[:1], task[:1]
    fixed_action = actions[:1].detach().requires_grad_(True)
    def action_map(value):
        return model(fixed_state, value, fixed_visual, fixed_task).flatten(1)
    jacobian = torch.func.jacrev(action_map)(fixed_action).squeeze(0).squeeze(1).flatten(1)
    singular = torch.linalg.svdvals(jacobian.float()).detach().cpu().numpy()
    probability = singular / max(singular.sum(), 1e-12)
    effective_rank = float(np.exp(-(probability * np.log(probability + 1e-12)).sum()))

    artifacts.paper_style()
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.45))
    sample_true = true_physical.detach().cpu().numpy().reshape(-1)
    sample_pred = pred_physical.detach().cpu().numpy().reshape(-1)
    rng = np.random.default_rng(1000)
    selected = rng.choice(len(sample_true), size=min(2500, len(sample_true)), replace=False)
    axes[0].scatter(sample_true[selected], sample_pred[selected], s=9, alpha=0.28, color="#3B67AF", edgecolors="none")
    lo, hi = np.percentile(sample_true[selected], [1, 99])
    axes[0].plot([lo, hi], [lo, hi], "--", color="#D34A24", linewidth=1.2)
    axes[0].set(title=f"Held-out physical consequence, $R^2$={physical_r2:.3f}", xlabel="Target delta", ylabel="Predicted delta")
    axes[1].semilogy(np.arange(1, len(singular) + 1), singular + 1e-9, "o-", color="#6F4DBF")
    axes[1].set(title=f"Action-to-consequence spectrum\neffective rank={effective_rank:.1f}", xlabel="Singular direction", ylabel="Singular value")
    figure.tight_layout()
    artifacts.save_figure(figure, run_dir / "diagnostics" / "stage1_consequence_diagnostics")
    plt.close(figure)
    return {"physical_r2": physical_r2, "physical_mse": model_mse, "no_action_mse": no_action_mse, "jacobian_effective_rank": effective_rank, "jacobian_singular_values": singular.tolist()}


def _plot_curves(history, run_dir):
    import matplotlib.pyplot as plt
    artifacts.paper_style()
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(8.3, 3.35))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train", color="#2457A7")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation", color="#D34A24")
    axes[0].set(title="Stage-1 consequence objective", xlabel="Epoch", ylabel="Smooth-L1 loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_physical"] for row in history], label="Physical", color="#168C78")
    axes[1].plot(epochs, [row["val_visual"] for row in history], label="Visual", color="#6F4DBF")
    axes[1].set(title="Held-out components", xlabel="Epoch", ylabel="Validation loss")
    axes[1].legend()
    figure.tight_layout()
    artifacts.save_figure(figure, run_dir / "curves" / "stage1_training_curves")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=PROJECT_ROOT / "artifacts" / "feature_stores" / "metaworld_mt50_smolvla_base")
    parser.add_argument("--run-name", default="mt50_full")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--visual-dim", type=int, default=32)
    parser.add_argument("--val-episodes-per-task", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-train-windows", type=int, default=0)
    parser.add_argument("--max-val-windows", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 training requires CUDA.")
    manifest = json.loads((args.store / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete", False):
        raise RuntimeError("Feature extraction is incomplete; resume stage1_extract_mt50.py first.")
    arrays = {
        "visual": np.load(args.store / "visual_features.npy", mmap_mode="r"),
        "state": np.load(args.store / "state.npy", mmap_mode="r"),
        "environment": np.load(args.store / "environment_state.npy", mmap_mode="r"),
        "action": np.load(args.store / "action.npy", mmap_mode="r"),
        "task": np.load(args.store / "task_index.npy", mmap_mode="r"),
        "episode": np.load(args.store / "episode_index.npy", mmap_mode="r"),
        "frame": np.load(args.store / "frame_index.npy", mmap_mode="r"),
    }
    starts = _window_starts(arrays["episode"], arrays["frame"], args.horizon)
    train_starts, val_starts, val_ids = _split_by_episode(starts, arrays["episode"], arrays["task"], args.val_episodes_per_task)
    rng = np.random.default_rng(args.seed)
    if args.max_train_windows:
        train_starts = rng.choice(train_starts, min(args.max_train_windows, len(train_starts)), replace=False)
    if args.max_val_windows:
        val_starts = rng.choice(val_starts, min(args.max_val_windows, len(val_starts)), replace=False)

    run_dir = artifacts.create_run_dir("stage1", args.run_name)
    mean, components = _fit_pca(arrays["visual"], train_starts, args.visual_dim, 50000, args.seed)
    visual = _project_features(arrays["visual"], mean, components, run_dir / "visual_pca.npy")
    statistics = _sequence_stats(train_starts, arrays["action"], arrays["environment"], visual, args.horizon)
    statistics["state_mean"] = np.asarray(arrays["state"][train_starts], dtype=np.float32).mean(axis=0)
    statistics["state_std"] = _safe_std(np.asarray(arrays["state"][train_starts], dtype=np.float32).std(axis=0))
    statistics["visual_context_mean"] = np.asarray(visual[train_starts], dtype=np.float32).mean(axis=0)
    statistics["visual_context_std"] = _safe_std(np.asarray(visual[train_starts], dtype=np.float32).std(axis=0))

    normalized_state = (np.asarray(arrays["state"], dtype=np.float32) - statistics["state_mean"]) / statistics["state_std"]
    normalized_visual_path = run_dir / "visual_pca_normalized.npy"
    normalized_visual = np.lib.format.open_memmap(normalized_visual_path, mode="w+", dtype="float32", shape=visual.shape)
    for position in range(0, len(visual), 8192):
        normalized_visual[position : position + 8192] = (visual[position : position + 8192] - statistics["visual_context_mean"]) / statistics["visual_context_std"]
    normalized_visual.flush()

    train_set = WindowDataset(
        train_starts, normalized_state, arrays["action"], arrays["environment"],
        normalized_visual, visual, arrays["task"], statistics, args.horizon,
    )
    val_set = WindowDataset(
        val_starts, normalized_state, arrays["action"], arrays["environment"],
        normalized_visual, visual, arrays["task"], statistics, args.horizon,
    )
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    config = consequence_module.MT50ConsequenceConfig(visual_dim=args.visual_dim, horizon=args.horizon)
    model = consequence_module.MT50ConsequenceNet(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-5)
    warmup_epochs = max(1, min(5, args.epochs // 10))
    def lr_factor(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda")
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, optimizer, scaler, "cuda", config.physical_effect_dim, True)
        val_metrics = _run_epoch(model, val_loader, optimizer, scaler, "cuda", config.physical_effect_dim, False)
        scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **{f"train_{key}": value for key, value in train_metrics.items()}, **{f"val_{key}": value for key, value in val_metrics.items()}}
        history.append(row)
        artifacts.append_jsonl(run_dir / "logs" / "metrics.jsonl", row)
        print(json.dumps(row))
        payload = {
            "schema_version": "cqfm.mt50.stage1.v1",
            "model": model.state_dict(), "config": config.to_dict(),
            "statistics": {key: value.tolist() for key, value in statistics.items()},
            "pca_mean": mean, "pca_components": components, "epoch": epoch,
            "metrics": row, "task_records": manifest.get("task_records", []),
        }
        torch.save(payload, run_dir / "checkpoints" / "last.pt")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            torch.save(payload, run_dir / "checkpoints" / "best.pt")
        _plot_curves(history, run_dir)

    best_payload = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cuda", weights_only=False)
    model.load_state_dict(best_payload["model"])
    diagnostics = _diagnostics(model, val_loader, statistics, run_dir, "cuda", config.physical_effect_dim)
    summary = {
        "run_dir": str(run_dir.resolve()), "best_epoch": best_payload["epoch"], "best_val_loss": best,
        "train_windows": len(train_set), "val_windows": len(val_set), "held_out_episode_count": len(val_ids),
        "diagnostics": diagnostics,
    }
    artifacts.write_json(run_dir / "evaluation" / "summary.json", summary)
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    artifacts.write_json(run_dir / "config.json", {**serializable_args, "model": config.to_dict()})
    np.savez(run_dir / "checkpoints" / "normalization_and_pca.npz", pca_mean=mean, pca_components=components, **statistics)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
