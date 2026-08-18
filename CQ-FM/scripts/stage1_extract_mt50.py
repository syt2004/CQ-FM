"""Extract frozen SmolVLA visual features and causal MT50 supervision arrays."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = REPO_ROOT / "CQ-FM" / "artifacts" / "feature_stores" / "metaworld_mt50_smolvla_base"


def _open_dataset_with_retry(
    dataset_root: Path,
    retries: int,
    retry_wait_seconds: float,
) -> LeRobotDataset:
    """Open MT50 while tolerating resumable Hugging Face network failures.

    ``snapshot_download`` keeps completed files in ``dataset_root``.  Recreating
    ``LeRobotDataset`` therefore resumes the snapshot instead of downloading the
    already completed shards again.
    """
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if attempt > 1:
                print(
                    f"MT50 download/open retry {attempt}/{retries}; "
                    "completed local shards will be reused.",
                    flush=True,
                )
            return LeRobotDataset(
                "lerobot/metaworld_mt50",
                root=dataset_root,
                revision="v3.0",
                video_backend="pyav",
                return_uint8=True,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:  # Network backends expose several exception types.
            last_error = error
            if attempt == retries:
                break
            delay = min(retry_wait_seconds * (2 ** (attempt - 1)), 60.0)
            print(
                f"MT50 download/open failed on attempt {attempt}/{retries}: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
            print(f"Retrying in {delay:.0f}s ...", flush=True)
            time.sleep(delay)
    assert last_error is not None
    raise RuntimeError(f"MT50 download/open failed after {retries} attempts") from last_error


def _open_array(path: Path, dtype: str, shape: tuple[int, ...], resume: bool) -> np.memmap:
    mode = "r+" if resume and path.exists() else "w+"
    return np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)


def _task_records(dataset: LeRobotDataset) -> list[dict]:
    if dataset.meta.tasks is None:
        return []
    frame = dataset.meta.tasks.reset_index()
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets" / "metaworld_mt50")
    parser.add_argument("--model-path", type=Path, default=REPO_ROOT / "checkpoints" / "smolvla_base")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means the complete dataset")
    parser.add_argument("--download-retries", type=int, default=8)
    parser.add_argument("--retry-wait-seconds", type=float, default=5.0)
    args = parser.parse_args()

    args.store.mkdir(parents=True, exist_ok=True)
    manifest_path = args.store / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    completed = int(previous.get("completed_frames", 0))

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 feature extraction requires CUDA on this Windows setup.")
    dataset = _open_dataset_with_retry(
        dataset_root=args.dataset_root,
        retries=max(1, args.download_retries),
        retry_wait_seconds=max(0.0, args.retry_wait_seconds),
    )
    total = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    if completed >= total and previous.get("complete", False):
        print(f"Feature store is already complete: {args.store}")
        return

    device = torch.device("cuda")
    # The fused SDPA CUDA path in torch 2.7/cu126 can intermittently trigger an
    # illegal memory access on Windows/Ada during long BF16 extraction jobs.
    # Eager attention computes the same frozen encoder function and is slower,
    # but is substantially more robust for this one-time feature cache.
    if os.name == "nt":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    policy = SmolVLAPolicy.from_pretrained(args.model_path, local_files_only=True)
    policy.eval()
    resize_width, resize_height = policy.config.resize_imgs_with_padding
    vlm_model = policy.model.vlm_with_expert.get_vlm_model()
    vision_encoder = vlm_model.vision_model
    connector = vlm_model.connector
    if hasattr(vision_encoder, "config"):
        vision_encoder.config._attn_implementation = "eager"
    vision_encoder.eval()
    connector.eval()
    vision_dtype = next(vision_encoder.parameters()).dtype

    # Only these two frozen modules are needed. Releasing the language/action
    # stacks reduces the CUDA footprint and makes an 8 GiB laptop GPU stable.
    del vlm_model
    del policy
    gc.collect()
    torch.cuda.empty_cache()

    indices = range(completed, total)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        # Pinned asynchronous copies have caused driver-level failures in long
        # Windows runs; a blocking copy is fast enough for this offline pass.
        pin_memory=False,
        persistent_workers=args.num_workers > 0,
    )

    arrays: dict[str, np.memmap] | None = None
    cursor = completed
    for batch in tqdm(loader, desc="Stage 1 / frozen SmolVLA features", dynamic_ncols=True):
        image = batch["observation.image"].to(device, non_blocking=False)
        if image.dtype == torch.uint8:
            image = image.float().div_(255.0)
        else:
            image = image.float()
        image = resize_with_pad(image, resize_height, resize_width, pad_value=0)
        image = image.mul(2.0).sub(1.0)
        with torch.inference_mode():
            hidden = vision_encoder(
                pixel_values=image.to(dtype=vision_dtype),
                patch_attention_mask=None,
            ).last_hidden_state
            tokens = connector(hidden)
            visual = tokens.float().mean(dim=1).cpu().numpy().astype(np.float16)

        if arrays is None:
            hidden_dim = int(visual.shape[1])
            resume = completed > 0
            arrays = {
                "visual": _open_array(args.store / "visual_features.npy", "float16", (total, hidden_dim), resume),
                "state": _open_array(args.store / "state.npy", "float32", (total, 4), resume),
                "environment": _open_array(args.store / "environment_state.npy", "float32", (total, 39), resume),
                "action": _open_array(args.store / "action.npy", "float32", (total, 4), resume),
                "task": _open_array(args.store / "task_index.npy", "int16", (total,), resume),
                "episode": _open_array(args.store / "episode_index.npy", "int32", (total,), resume),
                "frame": _open_array(args.store / "frame_index.npy", "int32", (total,), resume),
            }
        batch_size = visual.shape[0]
        end = cursor + batch_size
        arrays["visual"][cursor:end] = visual
        arrays["state"][cursor:end] = batch["observation.state"].cpu().numpy()[..., :4]
        arrays["environment"][cursor:end] = batch["observation.environment_state"].cpu().numpy()[..., :39]
        arrays["action"][cursor:end] = batch["action"].cpu().numpy()[..., :4]
        arrays["task"][cursor:end] = batch["task_index"].cpu().numpy().reshape(-1)
        arrays["episode"][cursor:end] = batch["episode_index"].cpu().numpy().reshape(-1)
        arrays["frame"][cursor:end] = batch["frame_index"].cpu().numpy().reshape(-1)
        cursor = end
        if cursor % max(args.batch_size * 100, 400) == 0 or cursor == total:
            for array in arrays.values():
                array.flush()
            manifest = {
                "schema_version": 1,
                "dataset_repo_id": "lerobot/metaworld_mt50",
                "dataset_revision": dataset.revision,
                "dataset_root": str(args.dataset_root.resolve()),
                "model_path": str(args.model_path.resolve()),
                "visual_feature": "mean pooled frozen SmolVLA connector tokens",
                "visual_extraction_backend": "windows_safe_eager_bfloat16",
                "visual_hidden_dim": int(arrays["visual"].shape[1]),
                "num_frames": total,
                "completed_frames": cursor,
                "complete": cursor == total,
                "fps": dataset.fps,
                "task_records": _task_records(dataset),
                "host": os.environ.get("COMPUTERNAME", "unknown"),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Complete feature store: {args.store}")


if __name__ == "__main__":
    main()
