param(
  [string[]]$Tasks = @("reach-v3", "button-press-v3", "push-v3"),
  [ValidateRange(1,100)][int]$Episodes = 3,
  [int]$Seed = 1017,
  [ValidatePattern('^\d{6}$')][string]$CheckpointStep = "001600",
  [ValidateRange(1,50)][int]$ExecutionHorizon = 5,
  [string]$CQFMPath = "",
  [string]$OutputRoot = "",
  [switch]$IncludeOfficialStage3,
  [switch]$SkipCompleted
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$SmolVLA = Join-Path $RepoRoot "checkpoints\smolvla_metaworld"
$StableRun = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage2\mt50_stable_cq_seed1000"
$DefaultCQFM = Join-Path $StableRun "checkpoints\$CheckpointStep\pretrained_model"
$CQFM = if ([string]::IsNullOrWhiteSpace($CQFMPath)) {
  $DefaultCQFM
} elseif ([System.IO.Path]::IsPathRooted($CQFMPath)) {
  [System.IO.Path]::GetFullPath($CQFMPath)
} else {
  [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $CQFMPath))
}
$Stage1 = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage1\mt50_full_seed1000\checkpoints\best.pt"
$Target = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage3\mt50_target_full\checkpoints\best.pt"
$Adapter = Join-Path $RepoRoot "CQ-FM\artifacts\stage3_visual_adapter\mt50_smolvla_official_to_stage1.pt"
$Manifest = Join-Path $RepoRoot "CQ-FM\artifacts\feature_stores\metaworld_mt50_smolvla_base\manifest.json"
$EnvConfig = Join-Path $RepoRoot "src\lerobot\envs\metaworld_config.json"

foreach ($Required in @(
  $Python, $Stage1, $Target, $Adapter, $Manifest, $EnvConfig,
  (Join-Path $SmolVLA "model.safetensors"), (Join-Path $SmolVLA "train_config.json"),
  (Join-Path $CQFM "model.safetensors"), (Join-Path $CQFM "train_config.json")
)) {
  if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) { throw "Missing screening prerequisite: $Required" }
}

$TrainConfig = Get-Content -LiteralPath (Join-Path $CQFM "train_config.json") -Raw | ConvertFrom-Json
$Accumulation = [int]$TrainConfig.accelerator.gradient_accumulation.steps
$AdaptationUpdates = [int]$CheckpointStep / $Accumulation
$ActionMean = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_action_mean)
$ActionStd = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_action_std)
$StateMean = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_state_mean)
$StateStd = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_state_std)
if ([int]$TrainConfig.policy.n_action_steps -ne $ExecutionHorizon) {
  Write-Warning "Checkpoint trained with h=$($TrainConfig.policy.n_action_steps); evaluation overrides it to h=$ExecutionHorizon."
}

if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
  $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $Root = Join-Path $RepoRoot "CQ-FM\artifacts\evaluations\stable_screen\step_${CheckpointStep}_seed_${Seed}_n_${Episodes}_h_${ExecutionHorizon}_$Stamp"
} elseif ([System.IO.Path]::IsPathRooted($OutputRoot)) {
  $Root = [System.IO.Path]::GetFullPath($OutputRoot)
} else {
  $Root = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $OutputRoot))
}
if ((Test-Path -LiteralPath $Root) -and -not $SkipCompleted) { throw "Screening output already exists: $Root" }
New-Item -ItemType Directory -Path $Root -Force | Out-Null

$Protocol = [ordered]@{
  comparison = "official SmolVLA vs stable CQ-FM Stage 2 vs stable CQ-FM Stage 2+3"
  purpose = "checkpoint screening; not a final SOTA claim"
  tasks = $Tasks
  seed = $Seed
  episodes_per_task = $Episodes
  camera_profile = "lerobot"
  execution_horizon = $ExecutionHorizon
  async_envs = $false
  batch_size = 1
  official_checkpoint = $SmolVLA
  cqfm_checkpoint = $CQFM
  cqfm_path_override = -not [string]::IsNullOrWhiteSpace($CQFMPath)
  cqfm_checkpoint_step = $CheckpointStep
  official_optimizer_updates = 5000
  cqfm_adaptation_updates = $AdaptationUpdates
  stage3_target_checkpoint = $Target
  stage1_checkpoint = $Stage1
  stage3_visual_adapter = $Adapter
  include_official_plus_stage3 = [bool]$IncludeOfficialStage3
  training_budget_matched = $false
  note = "All three arms share task, episode seeds, camera, and execution horizon. CQ-FM is initialized from the official checkpoint and has extra adaptation updates."
}
$Protocol | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Root "protocol.json") -Encoding utf8

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:MPLBACKEND = "Agg"

Write-Host "CQ-FM stable checkpoint screen" -ForegroundColor Cyan
Write-Host "  Checkpoint:  $CheckpointStep ($AdaptationUpdates adaptation updates)"
Write-Host "  Tasks:       $($Tasks -join ', ')"
Write-Host "  Seed range:  $Seed .. $($Seed + $Episodes - 1)"
Write-Host "  Horizon:     $ExecutionHorizon actions (all arms)"
Write-Host "  Output:      $Root"

function Invoke-Evaluation {
  param([string]$Task, [string]$Method, [string[]]$Arguments)
  $Output = Join-Path $Root "$Task\$Method"
  if ($SkipCompleted -and (Test-Path -LiteralPath (Join-Path $Output "eval_info.json") -PathType Leaf)) {
    Write-Host "  Reusing: $Output"
    return
  }
  & $Python @Arguments "--output_dir=$Output"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: task=$Task method=$Method" }
}

foreach ($Task in $Tasks) {
  if ($Task -notmatch '^[a-z0-9-]+-v3$') { throw "Invalid MetaWorld task: $Task" }
  $TaskIdOutput = & $Python (Join-Path $RepoRoot "CQ-FM\src\task_mapping.py") --task $Task --env-config $EnvConfig --manifest $Manifest
  if ($LASTEXITCODE -ne 0) { throw "Could not resolve dataset task id for $Task" }
  $TaskId = [int]($TaskIdOutput | Select-Object -Last 1)
  $Common = @(
    "-m", "lerobot.scripts.lerobot_eval",
    "--env.type=metaworld", "--env.task=$Task", "--env.camera_profile=lerobot", "--env.max_parallel_tasks=1",
    "--eval.batch_size=1", "--eval.n_episodes=$Episodes", "--eval.use_async_envs=false",
    "--seed=$Seed", "--policy.n_action_steps=$ExecutionHorizon"
  )
  $Stage3Args = @(
    "--policy.cq_checkpoint=$Stage1",
    "--policy.cq_policy_action_mean=$ActionMean", "--policy.cq_policy_action_std=$ActionStd",
    "--policy.cq_policy_state_mean=$StateMean", "--policy.cq_policy_state_std=$StateStd",
    "--policy.stage3_enabled=true", "--policy.stage3_target_checkpoint=$Target", "--policy.stage3_task_id=$TaskId",
    "--policy.stage3_correction_steps=1", "--policy.stage3_prior_weight=1.0",
    "--policy.stage3_smoothness_weight=0.1", "--policy.stage3_damping=0.02",
    "--policy.stage3_step_size=1.0", "--policy.stage3_trust_radius=0.08", "--policy.stage3_cg_iterations=12",
    "--policy.stage3_mc_samples=8", "--policy.stage3_uncertainty_temperature=0.08",
    "--policy.stage3_confidence_floor=0.15", "--policy.stage3_min_confidence=0.42",
    "--policy.stage3_max_ood_score=3.0", "--policy.stage3_max_linearization_error=0.02",
    "--policy.stage3_min_relative_decrease=0.005", "--policy.stage3_mc_seed=1729",
    "--policy.stage3_visual_adapter_checkpoint=$Adapter"
  )

  Write-Host "[$Task] official SmolVLA" -ForegroundColor Yellow
  Invoke-Evaluation $Task "smolvla_official" (@($Common) + @(
    "--policy.path=$SmolVLA", '--rename_map={"observation.image": "observation.images.camera1"}'
  ))

  if ($IncludeOfficialStage3) {
    Write-Host "[$Task] official SmolVLA + CQ-FM Stage 3" -ForegroundColor Yellow
    Invoke-Evaluation $Task "smolvla_stage3" (@($Common) + @(
      "--policy.path=$SmolVLA", '--rename_map={"observation.image": "observation.images.camera1"}'
    ) + $Stage3Args)
  }

  Write-Host "[$Task] CQ-FM Stage 2" -ForegroundColor Yellow
  Invoke-Evaluation $Task "cqfm_stage2" (@($Common) + @(
    "--policy.path=$CQFM", "--policy.stage3_enabled=false"
  ))

  Write-Host "[$Task] CQ-FM Stage 2+3 (task id $TaskId)" -ForegroundColor Yellow
  Invoke-Evaluation $Task "cqfm_stage2_stage3" (@($Common) + @(
    "--policy.path=$CQFM"
  ) + $Stage3Args)
}

$SummaryArgs = @((Join-Path $RepoRoot "CQ-FM\tools\summarize_cqfm_stable_screen.py"), "--root", $Root, "--tasks") + $Tasks
& $Python @SummaryArgs
if ($LASTEXITCODE -ne 0) { throw "Stable checkpoint summary failed" }
Write-Host "CQFM_STABLE_SCREEN_COMPLETE output=$Root" -ForegroundColor Green
