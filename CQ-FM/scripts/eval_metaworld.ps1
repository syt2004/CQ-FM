param(
  [Parameter(Mandatory = $true)]
  [ValidatePattern("^[a-z0-9-]+-v3$")]
  [string]$Task,
  [ValidateRange(1, 1000)]
  [int]$Episodes = 10,
  [int]$Seed = 1000,
  [ValidateSet("native", "paper")]
  [string]$Protocol = "native",
  [string]$PolicyPath = "checkpoints\smolvla_metaworld"
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Policy = if ([System.IO.Path]::IsPathRooted($PolicyPath)) {
  [System.IO.Path]::GetFullPath($PolicyPath)
} else {
  [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $PolicyPath))
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
  throw "Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath (Join-Path $Policy "model.safetensors") -PathType Leaf)) {
  throw "SmolVLA checkpoint is incomplete: $Policy"
}

$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Output = Join-Path $RepoRoot "CQ-FM\artifacts\evaluations\smolvla_official\$Task\seed_${Seed}_n_${Episodes}_${Protocol}_$RunStamp"
$Arguments = @(
  "-m", "lerobot.scripts.lerobot_eval",
  "--policy.path=$Policy",
  "--env.type=metaworld",
  "--env.task=$Task",
  "--env.camera_profile=lerobot",
  "--eval.batch_size=1",
  "--eval.n_episodes=$Episodes",
  "--eval.use_async_envs=false",
  "--output_dir=$Output",
  "--seed=$Seed",
  '--rename_map={"observation.image": "observation.images.camera1"}'
)
if ($Protocol -eq "paper") {
  $Arguments += "--policy.n_action_steps=1"
}

$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Write-Host "CQ-FM official baseline evaluation"
Write-Host "  Task:       $Task"
Write-Host "  Episodes:   $Episodes"
Write-Host "  Protocol:   $Protocol"
Write-Host "  Checkpoint: $Policy"
Write-Host "  Output:     $Output"

Push-Location $RepoRoot
try {
  & $Python @Arguments
  if ($LASTEXITCODE -ne 0) {
    throw "Evaluation failed with exit code $LASTEXITCODE"
  }
} finally {
  Pop-Location
}

Write-Host "Evaluation complete: $Output"
