$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Python = (Get-Command python -ErrorAction Stop).Source

Write-Host "Installing/validating PyInstaller for release build..." -ForegroundColor Yellow
& $Python -m pip install pyinstaller
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Preparing llama.cpp runtime and default model before packaging..." -ForegroundColor Yellow
& $Python -m game.llm.preflight --prepare
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building player executable..." -ForegroundColor Yellow
& $Python -m PyInstaller `
  --noconfirm `
  --name "MistIslandGame" `
  --add-data "frontend;frontend" `
  --add-data "config;config" `
  --add-data "game;game" `
  --add-data "runtime\llama.cpp;runtime\llama.cpp" `
  --add-data "models;models" `
  game_launcher.py

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Release build created under dist\\MistIslandGame." -ForegroundColor Green
