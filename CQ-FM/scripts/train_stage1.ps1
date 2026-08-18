param(
  [ValidateSet("full", "smoke")][string]$Profile = "full",
  [ValidateRange(1, 16)][int]$ExtractionBatch = 4,
  [ValidateRange(1, 20)][int]$DownloadRetries = 8
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$DatasetRoot = Join-Path $RepoRoot "datasets\metaworld_mt50"
$Store = if ($Profile -eq "full") {
  Join-Path $RepoRoot "CQ-FM\artifacts\feature_stores\metaworld_mt50_smolvla_base"
} else {
  Join-Path $RepoRoot "CQ-FM\artifacts\smoke\synthetic_mt50_store_ps1"
}
$RunName = if ($Profile -eq "full") { "mt50_full_seed1000" } else { "mt50_smoke_seed1000" }
$Run = Join-Path $RepoRoot "CQ-FM\artifacts\runs\stage1\$RunName"
$Best = Join-Path $Run "checkpoints\best.pt"
$LogRoot = Join-Path $RepoRoot "CQ-FM\artifacts\session_logs"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Transcript = Join-Path $LogRoot ("stage1_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing Python environment: $Python" }
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot "checkpoints\smolvla_base\model.safetensors") -PathType Leaf)) {
  throw "Missing official SmolVLA Base checkpoint."
}
$drive = [System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($RepoRoot))
if ($Profile -eq "full" -and -not (Test-Path -LiteralPath $Best -PathType Leaf) -and $drive.AvailableFreeSpace -lt 80GB) {
  throw ("Stage 1 requires at least 80 GiB free before MT50 download/extraction; available: {0:N1} GiB" -f ($drive.AvailableFreeSpace / 1GB))
}

$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "300"
$env:HF_HUB_ETAG_TIMEOUT = "60"
$Utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $Utf8
$OutputEncoding = $Utf8
& chcp.com 65001 | Out-Null
$env:HF_DATASETS_CACHE = Join-Path ([System.IO.Path]::GetDirectoryName($RepoRoot)) "h\d"
New-Item -ItemType Directory -Force -Path $env:HF_DATASETS_CACHE | Out-Null

Start-Transcript -Path $Transcript -Append | Out-Null
Push-Location $RepoRoot
try {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CQ-FM\scripts\verify.ps1
  if ($LASTEXITCODE -ne 0) { throw "CQ-FM verification failed." }

  if (Test-Path -LiteralPath $Best) {
    Write-Host "Existing Stage-1 checkpoint found; validating instead of overwriting." -ForegroundColor Yellow
  } else {
    if ($Profile -eq "full") {
      $ExtractArgs = @(
        ".\CQ-FM\scripts\stage1_extract_mt50.py",
        "--dataset-root", $DatasetRoot, "--store", $Store,
        "--model-path", (Join-Path $RepoRoot "checkpoints\smolvla_base"),
        "--batch-size", $ExtractionBatch, "--num-workers", 0,
        "--download-retries", $DownloadRetries
      )
      # Windows PowerShell can promote native stderr to a terminating error when
      # ErrorActionPreference is Stop.  Keep the live progress display and use
      # the process exit code explicitly so the fallback can run.
      $ExtractExit = 1
      for ($ExtractAttempt = 1; $ExtractAttempt -le 4; $ExtractAttempt++) {
        $ErrorActionPreference = "Continue"
        & $Python @ExtractArgs
        $ExtractExit = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
        if ($ExtractExit -eq 0) { break }
        if ($ExtractAttempt -lt 4) {
          $Manifest = Join-Path $Store "manifest.json"
          if (-not (Test-Path -LiteralPath $Manifest) -and $env:HF_HUB_DISABLE_XET -ne "1") {
            Write-Warning "Dataset download did not recover. Switching to standard HTTP; completed shards are preserved."
            $env:HF_HUB_DISABLE_XET = "1"
          } else {
            Write-Warning ("Feature extractor exited with code {0}. Restarting a clean CUDA process from the saved frame cursor ({1}/4)." -f $ExtractExit, $ExtractAttempt)
          }
          Start-Sleep -Seconds 5
        }
      }
      if ($ExtractExit -ne 0) { throw "Stage-1 feature extraction failed after resumable retries." }
    } else {
      & $Python .\CQ-FM\tools\make_synthetic_mt50_store.py --output $Store
      if ($LASTEXITCODE -ne 0) { throw "Synthetic Stage-1 store creation failed." }
    }

    $TrainArgs = @(
      ".\CQ-FM\scripts\stage1_train_mt50.py", "--store", $Store,
      "--run-name", $RunName, "--seed", 1000, "--horizon", 8,
      "--visual-dim", 32, "--val-episodes-per-task", 5,
      "--epochs", 120, "--batch-size", 512, "--num-workers", 0
    )
    if ($Profile -eq "smoke") {
      $TrainArgs = @(
        ".\CQ-FM\scripts\stage1_train_mt50.py", "--store", $Store,
        "--run-name", $RunName, "--seed", 1000, "--horizon", 8,
        "--visual-dim", 16, "--val-episodes-per-task", 1,
        "--epochs", 2, "--batch-size", 64, "--num-workers", 0,
        "--max-train-windows", 256, "--max-val-windows", 128
      )
    }
    & $Python @TrainArgs
    if ($LASTEXITCODE -ne 0) { throw "Stage-1 consequence training failed." }
  }

  $ValidationArgs = @(".\CQ-FM\tools\validate_stage1_checkpoint.py", "--run", $Run)
  if ($Profile -eq "smoke") { $ValidationArgs += "--allow-underfit" }
  & $Python @ValidationArgs
  if ($LASTEXITCODE -ne 0) { throw "Stage-1 artifact validation failed." }
  Write-Host "STAGE1_COMPLETE" -ForegroundColor Green
  Write-Host "Run: $Run"
  Write-Host "Feedback log: $Transcript"
} finally {
  Pop-Location
  Stop-Transcript | Out-Null
}
