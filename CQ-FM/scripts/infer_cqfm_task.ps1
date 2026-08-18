param(
  [string]$Task = "push-v3",
  [ValidateRange(1,100)][int]$Episodes = 10,
  [int]$Seed = 6000,
  [ValidateRange(1,50)][int]$ExecutionHorizon = 5,
  [string]$OutputRoot = "",
  [switch]$ListTasks
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Policy = Join-Path $RepoRoot "CQ-FM\artifacts\stage2_interpolation\alpha_025_step_001600"
$Stage1 = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage1\mt50_full_seed1000\checkpoints\best.pt"
$Target = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage3\mt50_target_full\checkpoints\best.pt"
$Adapter = Join-Path $RepoRoot "CQ-FM\artifacts\stage3_visual_adapter\mt50_smolvla_official_to_stage1.pt"
$Manifest = Join-Path $RepoRoot "CQ-FM\artifacts\feature_stores\metaworld_mt50_smolvla_base\manifest.json"
$EnvConfig = Join-Path $RepoRoot "src\lerobot\envs\metaworld_config.json"
$TaskMapper = Join-Path $RepoRoot "CQ-FM\src\task_mapping.py"

if (-not (Test-Path -LiteralPath $EnvConfig -PathType Leaf)) {
  throw "Missing MetaWorld task configuration: $EnvConfig"
}
$MetaWorld = Get-Content -LiteralPath $EnvConfig -Raw | ConvertFrom-Json
$AvailableTasks = @($MetaWorld.TASK_DESCRIPTIONS.PSObject.Properties.Name | Sort-Object)

if ($ListTasks) {
  Write-Host "Available MetaWorld MT50 tasks ($($AvailableTasks.Count))" -ForegroundColor Cyan
  foreach ($Name in $AvailableTasks) {
    Write-Host ("  {0,-32} {1}" -f $Name, $MetaWorld.TASK_DESCRIPTIONS.$Name)
  }
  exit 0
}

$Task = $Task.Trim().ToLowerInvariant()
if ($AvailableTasks -notcontains $Task) {
  throw "Unknown MetaWorld task '$Task'. Run this script with -ListTasks to show valid task names."
}

foreach ($Required in @(
  $Python, $Stage1, $Target, $Adapter, $Manifest, $TaskMapper,
  (Join-Path $Policy "model.safetensors"),
  (Join-Path $Policy "config.json"),
  (Join-Path $Policy "train_config.json")
)) {
  if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) {
    throw "Missing CQ-FM inference prerequisite: $Required"
  }
}

$TaskIdOutput = & $Python $TaskMapper --task $Task --env-config $EnvConfig --manifest $Manifest
if ($LASTEXITCODE -ne 0) { throw "Could not resolve the MT50 dataset task id for $Task" }
$TaskId = [int]($TaskIdOutput | Select-Object -Last 1)

$TrainConfig = Get-Content -LiteralPath (Join-Path $Policy "train_config.json") -Raw | ConvertFrom-Json
$ActionMean = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_action_mean)
$ActionStd = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_action_std)
$StateMean = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_state_mean)
$StateStd = ConvertTo-Json -Compress -InputObject @($TrainConfig.policy.cq_policy_state_std)

if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
  $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $Root = Join-Path $RepoRoot "CQ-FM\artifacts\inference\$Task\seed_${Seed}_n_${Episodes}_h_${ExecutionHorizon}_$Stamp"
} elseif ([System.IO.Path]::IsPathRooted($OutputRoot)) {
  $Root = [System.IO.Path]::GetFullPath($OutputRoot)
} else {
  $Root = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $OutputRoot))
}
if (Test-Path -LiteralPath $Root) {
  throw "Inference output already exists; choose another -OutputRoot: $Root"
}
New-Item -ItemType Directory -Path $Root -Force | Out-Null

$Protocol = [ordered]@{
  method = "CQ-FM Stage 1 + Stage 2 alpha=0.25 + Stage 3 closed loop"
  task = $Task
  task_description = $MetaWorld.TASK_DESCRIPTIONS.$Task
  mt50_task_id = $TaskId
  episodes = $Episodes
  seed = $Seed
  episode_seeds = "$Seed..$($Seed + $Episodes - 1)"
  camera_profile = "lerobot"
  execution_horizon = $ExecutionHorizon
  stage1_checkpoint = $Stage1
  stage2_policy = $Policy
  stage3_target_checkpoint = $Target
  stage3_visual_adapter = $Adapter
  stage3 = [ordered]@{
    correction_steps = 1
    prior_weight = 1.0
    smoothness_weight = 0.1
    damping = 0.02
    step_size = 1.0
    trust_radius = 0.08
    cg_iterations = 12
    mc_samples = 8
    uncertainty_temperature = 0.08
    confidence_floor = 0.15
    min_confidence = 0.42
    max_ood_score = 3.0
    max_linearization_error = 0.02
    min_relative_decrease = 0.005
    mc_seed = 1729
  }
}
$Protocol | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $Root "protocol.json") -Encoding utf8

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:MPLBACKEND = "Agg"

$Arguments = @(
  "-m", "lerobot.scripts.lerobot_eval",
  "--env.type=metaworld", "--env.task=$Task", "--env.camera_profile=lerobot", "--env.max_parallel_tasks=1",
  "--eval.batch_size=1", "--eval.n_episodes=$Episodes", "--eval.use_async_envs=false",
  "--seed=$Seed", "--policy.n_action_steps=$ExecutionHorizon", "--policy.path=$Policy",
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
  "--policy.stage3_visual_adapter_checkpoint=$Adapter", "--output_dir=$Root"
)

Write-Host "CQ-FM full closed-loop inference" -ForegroundColor Cyan
Write-Host "  Task:       $Task ($($MetaWorld.TASK_DESCRIPTIONS.$Task))"
Write-Host "  Task ID:    $TaskId"
Write-Host "  Episodes:   $Episodes (seeds $Seed .. $($Seed + $Episodes - 1))"
Write-Host "  Checkpoint: $Policy"
Write-Host "  Output:     $Root"

Push-Location $RepoRoot
try {
  & $Python @Arguments
  if ($LASTEXITCODE -ne 0) { throw "CQ-FM inference failed for $Task" }
} finally {
  Pop-Location
}

$EvalInfoPath = Join-Path $Root "eval_info.json"
if (-not (Test-Path -LiteralPath $EvalInfoPath -PathType Leaf)) {
  throw "Inference finished without eval_info.json: $EvalInfoPath"
}
$EvalInfo = Get-Content -LiteralPath $EvalInfoPath -Raw | ConvertFrom-Json
$Metrics = $EvalInfo.overall

Write-Host "CQFM_INFERENCE_COMPLETE" -ForegroundColor Green
Write-Host ("  Success:                {0:N2}% ({1} episodes)" -f [double]$Metrics.pc_success, [int]$Metrics.n_episodes)
Write-Host ("  Average sum reward:     {0:N6}" -f [double]$Metrics.avg_sum_reward)
Write-Host ("  Average maximum reward: {0:N6}" -f [double]$Metrics.avg_max_reward)
Write-Host ("  Jerk RMS:               {0:N6}" -f [double]$Metrics.jerk_rms)
Write-Host ("  Flying failure rate:    {0:N6}" -f [double]$Metrics.flying_failure_rate)
Write-Host ("  Action-bound violation: {0:N6}" -f [double]$Metrics.action_bound_violation_rate)
Write-Host ("  Non-finite action rate: {0:N6}" -f [double]$Metrics.nonfinite_rate)
Write-Host "  Metrics: $EvalInfoPath"
Write-Host "  Videos:"
foreach ($Video in @($Metrics.video_paths)) { Write-Host "    $Video" }
