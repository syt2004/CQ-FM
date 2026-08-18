# CQ-FM

Consequence-Quotient Flow Matching for vision-language-action policies.
This repository contains the complete Windows + LeRobot + MetaWorld
implementation used for the three-stage CQ-FM pipeline:

```text
Stage 1: consequence geometry
    -> Stage 2: consequence-quotient flow matching
    -> Stage 3: consequence-geometric closed-loop inference
```

The repository is a LeRobot fork because CQ-FM modifies the SmolVLA training
loss, policy forward path, MetaWorld integration, and evaluation loop. The
project-owned method, experiments, and entry points are isolated under
[`CQ-FM/`](CQ-FM/).

## Supported platform

- Windows 10/11 (PowerShell)
- Python 3.12, 64 bit
- NVIDIA CUDA GPU; tested on an RTX 4060 Laptop GPU with 8 GiB VRAM
- At least 80 GiB free disk space before a fresh Stage-1 run

The full MT50 dataset is approximately 42.7 GiB. It is downloaded and resumed
automatically during Stage 1. Released SmolVLA prerequisite weights require
approximately 1.7 GiB.

## 1. Clone and deploy

```powershell
git clone https://github.com/syt2004/CQ-FM.git
cd CQ-FM

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\setup_windows.ps1
```

Download the two released SmolVLA checkpoints used for initialization:

```powershell
.\.venv\Scripts\python.exe .\CQ-FM\tools\download_prerequisites.py
```

Verify CUDA, imports, checkpoint layout, and CQ-FM unit tests:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\verify.ps1
```

## 2. Stage 1 -- consequence geometry

This stage extracts frozen SmolVLA/MT50 features and learns the consequence
encoder whose pullback metric defines CQ-FM geometry.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\train_stage1.ps1 -Profile full
```

Output:

```text
CQ-FM/artifacts/runs/stage1/mt50_full_seed1000/checkpoints/best.pt
```

The feature extraction and training are resumable. Re-running the same command
validates a completed checkpoint instead of overwriting it.

## 3. Stage 2 -- CQ-FM policy adaptation

This stage initializes from the released MetaWorld SmolVLA policy, calibrates
the frozen visual coordinate adapter when needed, trains the CQ-FM action
expert, and publishes the selected alpha=0.25 policy.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\train_stage2_stable.ps1
```

Output policy:

```text
CQ-FM/artifacts/stage2_interpolation/alpha_025_step_001600/
```

Interrupted training resumes from `checkpoints/last` when the same command is
run again.

## 4. Stage 3 -- consequence-geometric closed loop

This stage trains the target consequence predictor `g_psi`, validates it, and
evaluates the complete Stage-1 + Stage-2 + Stage-3 method on the retained
three-task protocol.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\train_stage3.ps1
```

Output:

```text
CQ-FM/artifacts/runs/stage3/mt50_target_full/checkpoints/best.pt
CQ-FM/artifacts/evaluations/reproduction/
```

The default evaluation tasks are `reach-v3`, `button-press-v3`, and `push-v3`.
Each evaluation saves success/reward/safety metrics and one MP4 per episode.

## 5. Select a task and run final inference

List all 50 supported MetaWorld task names:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\infer_cqfm_task.ps1 -ListTasks
```

Choose one task and run the complete CQ-FM checkpoint. For example:

```powershell
$Task = "push-v3"

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\CQ-FM\scripts\infer_cqfm_task.ps1 `
  -Task $Task -Episodes 10 -Seed 6000
```

Replace `push-v3` with any name printed by `-ListTasks`, such as
`assembly-v3`, `button-press-v3`, or `reach-v3`.

Final inference automatically loads all four required components:

1. Stage-1 consequence encoder (`best.pt`)
2. Stage-2 CQ-FM SmolVLA policy (`model.safetensors`)
3. Stage-3 target predictor (`best.pt`)
4. Frozen visual coordinate adapter (`.pt`)

Outputs are saved below:

```text
CQ-FM/artifacts/inference/<task>/seed_<seed>_n_<episodes>_h_<horizon>_<time>/
```

Every run contains `protocol.json`, `eval_info.json`, MP4 videos, task success,
reward, jerk, action-bound violations, non-finite actions, flying-failure rate,
and Stage-3 correction diagnostics.

## Retained three-task result

| Task | Released SmolVLA | CQ-FM Stage 2 | Full CQ-FM |
|---|---:|---:|---:|
| Reach v3 | 50% | 50% | 50% |
| Button Press v3 | 100% | 100% | 100% |
| Push v3 | 70% | 70% | **80%** |
| Macro / 30 episodes | 73.33% | 73.33% | **76.67%** |

This is a scoped result under the fixed three-task held-out protocol, not a
claim over the complete MT50 benchmark.

## Important files

- `CQ-FM/src/cqfm_core.py`: differentiable pullback metric and Stage-1 model
- `CQ-FM/src/stage3_controller.py`: projected damped Gauss-Newton controller
- `src/lerobot/policies/smolvla/modeling_smolvla.py`: Stage-2/3 integration
- `src/lerobot/scripts/lerobot_eval.py`: video, success, safety, and Stage-3 metrics
- `CQ-FM/scripts/`: canonical Windows training and inference entry points

## Upstream

CQ-FM is built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
and SmolVLA. The upstream Apache-2.0 license and notices are retained.
