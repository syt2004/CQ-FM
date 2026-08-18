param(
  [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Venv = Join-Path $RepoRoot ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"

if ($Recreate -and (Test-Path -LiteralPath $Venv)) {
  $ResolvedVenv = (Resolve-Path -LiteralPath $Venv).Path
  if (-not $ResolvedVenv.StartsWith($RepoRoot + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to recreate a virtual environment outside the repository: $ResolvedVenv"
  }
  Remove-Item -LiteralPath $ResolvedVenv -Recurse -Force
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
  $Launcher = Get-Command py.exe -ErrorAction SilentlyContinue
  if ($null -eq $Launcher) {
    throw "Python launcher not found. Install 64-bit Python 3.12, then rerun this command."
  }
  & $Launcher.Source -3.12 -m venv $Venv
  if ($LASTEXITCODE -ne 0) { throw "Could not create the Python 3.12 virtual environment." }
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
$InstallTarget = $RepoRoot + "[smolvla,metaworld,training,test]"
& $Python -m pip install -e $InstallTarget
if ($LASTEXITCODE -ne 0) { throw "CQ-FM/LeRobot dependency installation failed." }

& $Python -c "import torch, metaworld, lerobot; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available')"
if ($LASTEXITCODE -ne 0) { throw "Installed environment import check failed." }

Write-Host "CQFM_WINDOWS_SETUP_COMPLETE" -ForegroundColor Green
Write-Host "Python: $Python"
Write-Host "Next: download the two released SmolVLA prerequisite checkpoints."
