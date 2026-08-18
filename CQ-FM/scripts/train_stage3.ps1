param(
  [string]$Stage1Checkpoint = "CQ-FM\artifacts\runs\stage1\mt50_full_seed1000\checkpoints\best.pt",
  [string]$Stage2Policy = "CQ-FM\artifacts\stage2_interpolation\alpha_025_step_001600",
  [ValidateRange(1,1000)][int]$Epochs = 80,
  [ValidateRange(1,8192)][int]$BatchSize = 1024,
  [ValidateRange(1,100)][int]$Episodes = 10,
  [ValidateRange(1,50)][int]$ExecutionHorizon = 5,
  [int]$Seed = 1000,
  [string[]]$Tasks = @("reach-v3", "button-press-v3", "push-v3")
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Stage1 = if ([System.IO.Path]::IsPathRooted($Stage1Checkpoint)) { [System.IO.Path]::GetFullPath($Stage1Checkpoint) } else { [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $Stage1Checkpoint)) }
$Policy = if ([System.IO.Path]::IsPathRooted($Stage2Policy)) { [System.IO.Path]::GetFullPath($Stage2Policy) } else { [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $Stage2Policy)) }
$Store = Join-Path $RepoRoot "CQ-FM\artifacts\feature_stores\metaworld_mt50_smolvla_base"
$Run = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage3\mt50_target_full"
$Target = Join-Path $Run "checkpoints\best.pt"
$LogRoot = Join-Path $RepoRoot "CQ-FM\artifacts\session_logs"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogRoot "stage3_$Stamp.log"
$EvalRoot = Join-Path $RepoRoot "CQ-FM\artifacts\evaluations\reproduction\seed_${Seed}_n_${Episodes}_h_${ExecutionHorizon}_$Stamp"

foreach ($Task in $Tasks) {
  if ($Task -notmatch "^[a-z0-9-]+-v3$") { throw "Invalid Meta-World task name: $Task" }
}
foreach ($Required in @($Python, $Stage1, (Join-Path $Policy "model.safetensors"), (Join-Path $Policy "config.json"), (Join-Path $Store "manifest.json"))) {
  if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) { throw "Missing Stage-3 prerequisite: $Required" }
}

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MPLBACKEND = "Agg"
$Utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $Utf8
$OutputEncoding = $Utf8
& chcp.com 65001 | Out-Null

Start-Transcript -Path $Transcript -Append | Out-Null
Push-Location $RepoRoot
try {
  Write-Host "Stage-3 formal pipeline" -ForegroundColor Cyan
  Write-Host "  Stage 1: $Stage1"
  Write-Host "  Stage 2: $Policy"
  Write-Host "  g_psi:   $Run"
  Write-Host "  Eval:    $EvalRoot"

  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CQ-FM\scripts\verify.ps1
  if ($LASTEXITCODE -ne 0) { throw "CQ-FM verification failed" }
  & $Python .\CQ-FM\tools\validate_stage1_checkpoint.py --run (Split-Path (Split-Path $Stage1 -Parent) -Parent)
  if ($LASTEXITCODE -ne 0) { throw "Stage-1 checkpoint validation failed" }

  $TargetArgs = @(
    ".\CQ-FM\scripts\stage3_train_target.py", "--stage1", $Stage1, "--store", $Store,
    "--run-name", "mt50_target_full", "--epochs", $Epochs, "--batch-size", $BatchSize,
    "--val-episodes-per-task", 5, "--seed", $Seed,
    "--physical-weight", 1.0, "--visual-weight", 0.5
  )
  if (Test-Path -LiteralPath (Join-Path $Run "checkpoints\last.pt") -PathType Leaf) {
    $TargetArgs += "--resume"
  }
  & $Python @TargetArgs
  if ($LASTEXITCODE -ne 0) { throw "g_psi training failed; run this same command again to resume exactly" }

  & $Python .\CQ-FM\tools\validate_stage3_checkpoint.py --run $Run --stage1 $Stage1 --expected-epochs $Epochs
  if ($LASTEXITCODE -ne 0) { throw "Stage-3 target checkpoint validation failed" }

  & .\CQ-FM\scripts\eval_cqfm_stable_screen.ps1 `
    -Tasks $Tasks -Episodes $Episodes -Seed $Seed -CheckpointStep "001600" `
    -ExecutionHorizon $ExecutionHorizon -CQFMPath $Policy -OutputRoot $EvalRoot
  if ($LASTEXITCODE -ne 0) { throw "Three-task CQ-FM evaluation failed" }

  Write-Host "STAGE3_COMPLETE" -ForegroundColor Green
  Write-Host "Target run: $Run"
  Write-Host "Evaluation: $EvalRoot"
  Write-Host "Feedback log: $Transcript"
} finally {
  Pop-Location
  Stop-Transcript | Out-Null
}
