param(
  [ValidateRange(1,8)][int]$MicroBatch = 4,
  [ValidateRange(100,2000)][int]$AdaptationUpdates = 500,
  [ValidateRange(0.0001,0.05)][double]$CQWeight = 0.01,
  [string]$Stage1Checkpoint = "CQ-FM\artifacts\runs\stage1\mt50_full_seed1000\checkpoints\best.pt"
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Dataset = Join-Path $RepoRoot "datasets\metaworld_mt50"
$Stage1 = if ([System.IO.Path]::IsPathRooted($Stage1Checkpoint)) { $Stage1Checkpoint } else { Join-Path $RepoRoot $Stage1Checkpoint }
$VisualAdapter = Join-Path $RepoRoot "CQ-FM\artifacts\stage3_visual_adapter\mt50_smolvla_official_to_stage1.pt"
$Init = Join-Path $RepoRoot "CQ-FM\artifacts\stage2_init\mt50_cqfm_stable"
$Run = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage2\mt50_stable_cq_seed1000"
$Selected = Join-Path $Run "checkpoints\001600\pretrained_model"
$Published = Join-Path $RepoRoot "CQ-FM\artifacts\stage2_interpolation\alpha_025_step_001600"
$LogRoot = Join-Path $RepoRoot "CQ-FM\artifacts\session_logs"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Transcript = Join-Path $LogRoot ("stage2_stable_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
if ((32 % $MicroBatch) -ne 0) { throw "MicroBatch must divide effective batch 32." }
$Accumulation = 32 / $MicroBatch
$MicroSteps = $AdaptationUpdates * $Accumulation
$SaveEvery = $Accumulation * 100
$EvalEvery = $Accumulation * 100

foreach ($Required in @($Python, $Stage1, (Join-Path $Dataset "meta\stats.json"), (Join-Path $RepoRoot "checkpoints\smolvla_metaworld\model.safetensors"))) {
  if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) { throw "Missing stable Stage-2 prerequisite: $Required" }
}
if ((Test-Path -LiteralPath (Join-Path $Published "model.safetensors") -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $Published "interpolation_contract.json") -PathType Leaf)) {
  Write-Host "STAGE2_STABLE_COMPLETE (published checkpoint already exists)" -ForegroundColor Green
  Write-Host "Best policy: $Published"
  exit 0
}
$env:PYTHONUTF8 = "1"; $env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetDirectoryName($RepoRoot)) "h\d"
New-Item -ItemType Directory -Force -Path $env:HF_DATASETS_CACHE | Out-Null

Start-Transcript -Path $Transcript -Append | Out-Null
Push-Location $RepoRoot
try {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CQ-FM\scripts\verify.ps1
  if ($LASTEXITCODE -ne 0) { throw "CQ-FM verification failed." }
  if (-not (Test-Path -LiteralPath $VisualAdapter -PathType Leaf)) {
    Write-Host "Calibrating the frozen SmolVLA-to-Stage-1 visual coordinate adapter." -ForegroundColor Cyan
    & $Python .\CQ-FM\scripts\calibrate_stage3_visual_adapter.py `
      --stage1 $Stage1 `
      --policy (Join-Path $RepoRoot "checkpoints\smolvla_metaworld") `
      --output $VisualAdapter
    if ($LASTEXITCODE -ne 0) { throw "Visual coordinate adapter calibration failed." }
  }
  & $Python .\CQ-FM\scripts\prepare_stage2_stable_init.py --stage1 $Stage1 --visual-adapter $VisualAdapter --dataset-root $Dataset --output $Init --cq-weight $CQWeight
  if ($LASTEXITCODE -ne 0) { throw "Stable Stage-2 initialization failed." }

  $Resume = $false
  $ConfigPath = ""
  if (Test-Path -LiteralPath $Run) {
    $ConfigPath = Join-Path $Run "checkpoints\last\pretrained_model\train_config.json"
    $StatePath = Join-Path $Run "checkpoints\last\training_state\training_step.json"
    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf) -or -not (Test-Path -LiteralPath $StatePath -PathType Leaf)) {
      throw "Stable run exists but is not resumable: $Run"
    }
    $Saved = [int]((Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json).step)
    if ($Saved -ge $MicroSteps) {
      Write-Host "Stable Stage-2 already complete at $Saved micro-steps." -ForegroundColor Yellow
    } else { $Resume = $true }
  }

  if (-not (Test-Path -LiteralPath (Join-Path $Run "checkpoints\last\training_state\training_step.json")) -or $Resume) {
    if ($Resume) {
      $Arguments = @(
        "-m", "lerobot.scripts.lerobot_train", "--config_path=$ConfigPath", "--resume=true",
        "--steps=$MicroSteps", "--batch_size=$MicroBatch", "--accelerator.gradient_accumulation.steps=$Accumulation",
        "--save_freq=$SaveEvery", "--checkpoint_keep_last=5", "--env_eval_freq=$EvalEvery",
        "--eval.n_episodes=2", "--wandb.enable=false"
      )
    } else {
      $Arguments = @(
        "-m", "lerobot.scripts.lerobot_train",
        "--dataset.repo_id=lerobot/metaworld_mt50", "--dataset.root=$Dataset", "--dataset.revision=v3.0",
        "--dataset.video_backend=pyav", "--dataset.use_imagenet_stats=false",
        "--output_dir=$Run", "--job_name=cqfm-mt50-stage2-stable",
        "--steps=$MicroSteps", "--batch_size=$MicroBatch", "--accelerator.gradient_accumulation.steps=$Accumulation",
        "--accelerator.mixed_precision=bf16", "--seed=1000", "--cudnn_deterministic=true",
        "--num_workers=2", "--prefetch_factor=2", "--eval_steps=0", "--save_freq=$SaveEvery",
        "--checkpoint_keep_last=5", "--log_freq=$([math]::Max($Accumulation * 5, 20))",
        "--env.type=metaworld", "--env.task=reach-v3,button-press-v3", "--env.max_parallel_tasks=1",
        "--env_eval_freq=$EvalEvery", "--eval.batch_size=1", "--eval.n_episodes=2", "--eval.use_async_envs=false",
        "--wandb.enable=false", "--policy.push_to_hub=false", "--policy.path=$Init",
        "--policy.freeze_vision_encoder=true", "--policy.train_expert_only=true", "--policy.train_state_proj=false",
        "--policy.n_action_steps=5",
        "--policy.optimizer_lr=0.00001", "--optimizer.type=adamw", "--optimizer.lr=0.00001",
        "--policy.scheduler_warmup_steps=50", "--policy.scheduler_decay_steps=$AdaptationUpdates",
        "--scheduler.type=cosine_decay_with_warmup", "--scheduler.num_warmup_steps=50", "--scheduler.num_decay_steps=$AdaptationUpdates",
        "--scheduler.peak_lr=0.00001", "--scheduler.decay_lr=0.000001"
      )
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stable Stage-2 training failed; rerun this exact command to resume." }
  }
  & $Python .\CQ-FM\tools\plot_stage2_training.py --run $Run
  if ($LASTEXITCODE -ne 0) { throw "Stable Stage-2 plotting failed." }
  if (-not (Test-Path -LiteralPath (Join-Path $Selected "model.safetensors") -PathType Leaf)) {
    throw "Selected Stage-2 checkpoint is missing: $Selected"
  }
  & $Python .\CQ-FM\tools\interpolate_cqfm_checkpoint.py `
    --anchor (Join-Path $RepoRoot "checkpoints\smolvla_metaworld") `
    --adapted $Selected --alpha 0.25 --output $Published
  if ($LASTEXITCODE -ne 0) { throw "Stage-2 anchor interpolation failed." }
  Write-Host "STAGE2_STABLE_COMPLETE" -ForegroundColor Green
  Write-Host "Best policy: $Published"
  Write-Host "Feedback log: $Transcript"
} finally {
  Pop-Location
  Stop-Transcript | Out-Null
}
