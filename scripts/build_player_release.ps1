$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Python = (Get-Command python -ErrorAction Stop).Source
$BuildRoot = Join-Path $ProjectRoot "build"
$StageRoot = Join-Path $BuildRoot "player_staging"

Write-Host "Installing/validating PyInstaller for release build..." -ForegroundColor Yellow
& $Python -m pip install pyinstaller
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Preparing clean staging directory..." -ForegroundColor Yellow
if (Test-Path -LiteralPath $StageRoot) {
  Remove-Item -LiteralPath $StageRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageRoot | Out-Null

Copy-Item -LiteralPath (Join-Path $ProjectRoot "game_launcher.py") -Destination $StageRoot
foreach ($dir in @("frontend", "config", "game")) {
  Copy-Item -LiteralPath (Join-Path $ProjectRoot $dir) -Destination (Join-Path $StageRoot $dir) -Recurse
}

foreach ($excluded in @(".git", ".agents", "models", "runtime", "tests")) {
  $target = Join-Path $StageRoot $excluded
  if (Test-Path -LiteralPath $target) {
    Remove-Item -LiteralPath $target -Recurse -Force
  }
}
Get-ChildItem -LiteralPath $StageRoot -Directory -Recurse -Force -Filter "__pycache__" | ForEach-Object {
  Remove-Item -LiteralPath $_.FullName -Recurse -Force
}

Write-Host "Building player executable..." -ForegroundColor Yellow
Write-Host "Package excludes .git, .agents, models, runtime, __pycache__, and tests. Runtime/model files are prepared on first launch." -ForegroundColor DarkYellow
Push-Location $StageRoot
& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --name "MistIslandGame" `
  --add-data "frontend;frontend" `
  --add-data "config;config" `
  --add-data "game;game" `
  --exclude-module "tests" `
  game_launcher.py
$buildExitCode = $LASTEXITCODE
Pop-Location

if ($buildExitCode -ne 0) { exit $buildExitCode }

if (Test-Path -LiteralPath (Join-Path $ProjectRoot "dist\MistIslandGame")) {
  Remove-Item -LiteralPath (Join-Path $ProjectRoot "dist\MistIslandGame") -Recurse -Force
}
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "dist") | Out-Null
Copy-Item -LiteralPath (Join-Path $StageRoot "dist\MistIslandGame") -Destination (Join-Path $ProjectRoot "dist\MistIslandGame") -Recurse

Write-Host "Release build created under dist\\MistIslandGame." -ForegroundColor Green
