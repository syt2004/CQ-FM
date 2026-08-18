"""Fit a frozen affine bridge from Stage-2 visual features to Stage-1 coordinates."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

# Keep every cache write inside the project.  This is required by the Windows
# workspace sandbox and also makes the calibration artifact self-contained.
_REPO_HINT = Path(__file__).resolve().parents[2]
_SHORT_HF_CACHE = _REPO_HINT.parent / ".hf"
os.environ.setdefault(
    "HF_DATASETS_CACHE",
    str(_SHORT_HF_CACHE / "datasets"),
)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "CQ-FM"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "artifacts" / ".matplotlib"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _balanced_indices(task: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    task_ids = np.unique(task)
    per_task = int(np.ceil(count / len(task_ids)))
    chosen = []
    for task_id in task_ids:
        available = np.flatnonzero(task == task_id)
        chosen.extend(rng.choice(available, min(per_task, len(available)), replace=False).tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    if len(chosen) > count:
        chosen = rng.choice(chosen, count, replace=False)
    return np.sort(chosen)


def _stratified_validation_mask(tasks: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(tasks), dtype=bool)
    for task_id in np.unique(tasks):
        positions = np.flatnonzero(tasks == task_id)
        keep = max(1, int(round(len(positions) * fraction)))
        mask[rng.choice(positions, keep, replace=False)] = True
    return mask


def _r2(target: np.ndarray, prediction: np.ndarray) -> float:
    residual = float(np.square(target - prediction).sum())
    centered = target - target.mean(axis=0, keepdims=True)
    return 1.0 - residual / max(float(np.square(centered).sum()), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets" / "metaworld_mt50")
    parser.add_argument(
        "--store",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "feature_stores" / "metaworld_mt50_smolvla_base",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage3_visual_adapter" / "mt50_stage2_to_stage1.pt",
    )
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1024 or args.batch_size <= 0:
        raise ValueError("samples must be >=1024 and batch-size must be positive")
    if not 0.05 <= args.validation_fraction <= 0.5 or args.ridge <= 0:
        raise ValueError("validation-fraction must be in [0.05, 0.5] and ridge must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Visual coordinate calibration requires CUDA on this Windows setup")
    for path in (
        args.stage1,
        args.policy / "model.safetensors",
        args.store / "visual_features.npy",
        args.store / "task_index.npy",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite visual adapter: {args.output}")

    if os.name == "nt":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    stage1 = torch.load(args.stage1, map_location="cpu", weights_only=False)
    if stage1.get("schema_version") != "cqfm.mt50.stage1.v1":
        raise ValueError("Invalid Stage-1 checkpoint")
    task = np.load(args.store / "task_index.npy", mmap_mode="r")
    indices = _balanced_indices(task, min(args.samples, len(task)), args.seed)
    selected_tasks = np.asarray(task[indices], dtype=np.int64)
    validation = _stratified_validation_mask(selected_tasks, args.validation_fraction, args.seed + 1)

    dataset = LeRobotDataset(
        "lerobot/metaworld_mt50",
        root=args.dataset_root,
        revision="v3.0",
        video_backend="pyav",
        return_uint8=True,
    )
    if len(dataset) != len(task):
        raise ValueError(f"Dataset/store length mismatch: {len(dataset)} != {len(task)}")

    policy = SmolVLAPolicy.from_pretrained(args.policy, local_files_only=True)
    policy.eval()
    resize_width, resize_height = policy.config.resize_imgs_with_padding
    vlm_model = policy.model.vlm_with_expert.get_vlm_model()
    vision_encoder, connector = vlm_model.vision_model, vlm_model.connector
    if hasattr(vision_encoder, "config"):
        vision_encoder.config._attn_implementation = "eager"
    vision_encoder.eval(); connector.eval()
    vision_dtype = next(vision_encoder.parameters()).dtype
    del vlm_model, policy
    gc.collect(); torch.cuda.empty_cache()

    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    current_batches = []
    for batch in tqdm(loader, desc="Stage-2 visual coordinates", dynamic_ncols=True):
        image = batch["observation.image"].cuda(non_blocking=False)
        image = image.float().div_(255.0) if image.dtype == torch.uint8 else image.float()
        image = resize_with_pad(image, resize_height, resize_width, pad_value=0)
        image = image.mul(2.0).sub(1.0)
        with torch.inference_mode():
            hidden = vision_encoder(pixel_values=image.to(dtype=vision_dtype), patch_attention_mask=None).last_hidden_state
            current_batches.append(connector(hidden).float().mean(dim=1).cpu())
    current = torch.cat(current_batches).numpy()
    if len(current) != len(indices):
        raise RuntimeError("Visual extraction did not preserve selected-index cardinality")

    base_raw = np.load(args.store / "visual_features.npy", mmap_mode="r")
    pca_mean = np.asarray(stage1["pca_mean"], dtype=np.float32)
    pca_components = np.asarray(stage1["pca_components"], dtype=np.float32)
    statistics = stage1["statistics"]
    target = (np.asarray(base_raw[indices], dtype=np.float32) - pca_mean) @ pca_components
    target = (
        target - np.asarray(statistics["visual_context_mean"], dtype=np.float32)
    ) / np.maximum(np.asarray(statistics["visual_context_std"], dtype=np.float32), 1e-8)

    train = ~validation
    input_mean = current[train].mean(axis=0)
    input_std = current[train].std(axis=0)
    input_std = np.where(input_std < 1e-6, 1.0, input_std)
    x = (current - input_mean) / input_std
    bias = target[train].mean(axis=0)
    x_train = torch.from_numpy(x[train]).float()
    y_train = torch.from_numpy(target[train] - bias).float()
    gram = x_train.T @ x_train
    gram.diagonal().add_(args.ridge * len(x_train))
    weight = torch.linalg.solve(gram, x_train.T @ y_train)
    prediction = x @ weight.numpy() + bias

    unaligned = (current - pca_mean) @ pca_components
    unaligned = (
        unaligned - np.asarray(statistics["visual_context_mean"], dtype=np.float32)
    ) / np.maximum(np.asarray(statistics["visual_context_std"], dtype=np.float32), 1e-8)
    target_rms = np.sqrt(np.square(target).mean(axis=1))
    unaligned_rms = np.sqrt(np.square(unaligned).mean(axis=1))
    aligned_rms = np.sqrt(np.square(prediction).mean(axis=1))
    metrics = {
        "samples": int(len(indices)),
        "train_samples": int(train.sum()),
        "validation_samples": int(validation.sum()),
        "tasks": int(len(np.unique(selected_tasks))),
        "ridge": float(args.ridge),
        "train_mse": float(np.square(prediction[train] - target[train]).mean()),
        "validation_mse": float(np.square(prediction[validation] - target[validation]).mean()),
        "train_r2": float(_r2(target[train], prediction[train])),
        "validation_r2": float(_r2(target[validation], prediction[validation])),
        "target_rms_mean": float(target_rms[validation].mean()),
        "unaligned_rms_mean": float(unaligned_rms[validation].mean()),
        "aligned_rms_mean": float(aligned_rms[validation].mean()),
        "aligned_rms_p95": float(np.percentile(aligned_rms[validation], 95)),
    }
    payload = {
        "schema_version": "cqfm.stage3-visual-adapter.v1",
        "stage1_sha256": _sha256(args.stage1),
        "policy_sha256": _sha256(args.policy / "model.safetensors"),
        "input_dim": int(current.shape[1]),
        "output_dim": int(target.shape[1]),
        "input_mean": input_mean,
        "input_std": input_std,
        "weight": weight.numpy(),
        "bias": bias,
        "metrics": metrics,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)

    figure_root = args.output.parent / "paper_figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    (figure_root / "visual_adapter_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.15))
    flat_target = target[validation].reshape(-1)
    flat_prediction = prediction[validation].reshape(-1)
    choose = np.random.default_rng(args.seed).choice(len(flat_target), min(3000, len(flat_target)), replace=False)
    axes[0].scatter(flat_target[choose], flat_prediction[choose], s=7, alpha=0.25, color="#2457A7", edgecolors="none")
    low, high = np.percentile(flat_target[choose], [1, 99])
    axes[0].plot([low, high], [low, high], "--", color="#D34A24", linewidth=1.2)
    axes[0].set(title=f"Held-out alignment ($R^2$={metrics['validation_r2']:.3f})", xlabel="Stage-1 coordinate", ylabel="Aligned Stage-2 coordinate")
    axes[1].boxplot(
        [target_rms[validation], unaligned_rms[validation], aligned_rms[validation]],
        tick_labels=["Stage-1", "Unaligned", "Aligned"], showfliers=False,
    )
    axes[1].set(title="Visual OOD radius", ylabel="Standardized RMS")
    dimension_r2 = [
        _r2(target[validation, i : i + 1], prediction[validation, i : i + 1])
        for i in range(target.shape[1])
    ]
    axes[2].bar(np.arange(len(dimension_r2)), dimension_r2, color="#4C9F70")
    axes[2].axhline(0, color="black", linewidth=0.7)
    axes[2].set(title="Per-coordinate generalization", xlabel="PCA consequence coordinate", ylabel="$R^2$")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(figure_root / "visual_adapter_alignment.png", dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(figure_root / "visual_adapter_alignment.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(json.dumps(metrics, indent=2))
    print(f"STAGE3_VISUAL_ADAPTER_COMPLETE output={args.output}")


if __name__ == "__main__":
    main()
