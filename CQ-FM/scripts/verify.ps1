param(
  [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Checkpoint = Join-Path $RepoRoot "checkpoints\smolvla_metaworld"
$TempRoot = Join-Path $RepoRoot "CQ-FM\artifacts\tmp"
$PytestTemp = Join-Path $TempRoot ("pytest_{0}_{1}" -f $PID, (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
$Required = @(
  $Python,
  (Join-Path $Checkpoint "model.safetensors"),
  (Join-Path $Checkpoint "config.json"),
  (Join-Path $Checkpoint "train_config.json"),
  (Join-Path $RepoRoot "CQ-FM\src\cqfm_core.py")
)

foreach ($Path in $Required) {
  if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
    throw "Required file is missing: $Path"
  }
}

$env:PYTHONUTF8 = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TEMP = $TempRoot
$env:TMP = $TempRoot
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null

Push-Location $RepoRoot
try {
  & $Python -c "import torch, metaworld; from lerobot.policies.smolvla.cqfm import ConsequencePullbackMetric; print('CUDA:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available'); print('Imports: OK')"
  if ($LASTEXITCODE -ne 0) { throw "Import check failed" }

  # A unique base temp avoids Windows directory-handle collisions when a
  # previous/aborted pytest process still owns its old cleanup directory.
  & $Python -m pytest CQ-FM\tests -q --basetemp $PytestTemp
  if ($LASTEXITCODE -ne 0) { throw "CQ-FM tests failed" }

  if ($Smoke) {
    & (Join-Path $PSScriptRoot "eval_metaworld.ps1") -Task button-press-v3 -Episodes 1 -Seed 1000
    if ($LASTEXITCODE -ne 0) { throw "MetaWorld smoke evaluation failed" }
  }
} finally {
  Pop-Location
}

Write-Host "CQ-FM verification passed."
