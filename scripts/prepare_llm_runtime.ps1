$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$Python = (Get-Command python -ErrorAction Stop).Source

Write-Host "Preparing llama.cpp runtime and GGUF model..." -ForegroundColor Yellow
& $Python -m game.llm.preflight --prepare
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Failed to prepare llama.cpp runtime/GGUF model." -ForegroundColor Red
    Write-Host "You can fix this by either:" -ForegroundColor Yellow
    Write-Host "  1. Put llama-cli.exe under runtime\\llama.cpp\\bin, or set LLM_EXECUTABLE_PATH in .env." -ForegroundColor Yellow
    Write-Host "  2. Put the configured GGUF model under models\\, or set LLM_MODEL_PATH to a .gguf file in .env." -ForegroundColor Yellow
    Write-Host "  3. Set model sources in config\\model.json if automatic Hugging Face download is blocked." -ForegroundColor Yellow
    exit $LASTEXITCODE
}

Write-Host "llama.cpp runtime and GGUF model are ready."
