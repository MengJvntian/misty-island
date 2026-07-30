$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$RuntimeDir = Join-Path $ProjectRoot "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$PidFile = Join-Path $RuntimeDir "local_game.pids.json"

# Clean up leftover pid file and old processes
if (Test-Path -LiteralPath $PidFile) {
    Write-Host "Detected leftover pid file, cleaning up old game processes..."
    try {
        $old = Get-Content -Raw -LiteralPath $PidFile | ConvertFrom-Json
        foreach ($p in @($old.api_pid, $old.frontend_pid)) {
            if ($p) {
                try { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } catch {}
            }
        }
    } catch {}
    Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue
}

# Free ports 8080, 5500 and llama-server 18080
foreach ($port in @(8080, 5500, 18080)) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
        foreach ($c in $conns) {
            try { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue } catch {}
        }
    } catch {}
}
Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -like (Join-Path $ProjectRoot "runtime\\llama.cpp\\*")
} | ForEach-Object {
    try { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } catch {}
}

$Python = (Get-Command python -ErrorAction Stop).Source

& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "prepare_llm_runtime.ps1")
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Local llama.cpp runtime/GGUF model preparation failed. Game startup stopped to avoid silent fallback dialogue." -ForegroundColor Red
    exit 1
}

Write-Host "Starting persistent llama-server and loading GGUF model..."
& $Python -m game.llm.preflight --start-server
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Persistent llama-server startup failed. Game startup stopped to avoid first-chat timeout." -ForegroundColor Red
    Write-Host "Check runtime\\llama_server.error.log for llama.cpp details." -ForegroundColor Yellow
    exit 1
}

$ApiLog = Join-Path $RuntimeDir "local_api.log"
$ApiErrorLog = Join-Path $RuntimeDir "local_api.error.log"
$WebLog = Join-Path $RuntimeDir "local_frontend.log"
$WebErrorLog = Join-Path $RuntimeDir "local_frontend.error.log"

# Start API and static frontend server in background
$Api = Start-Process -FilePath $Python -ArgumentList @("-m", "game.server") -WorkingDirectory $ProjectRoot -RedirectStandardOutput $ApiLog -RedirectStandardError $ApiErrorLog -WindowStyle Hidden -PassThru
$Web = Start-Process -FilePath $Python -ArgumentList @("-m", "http.server", "5500", "--directory", "frontend") -WorkingDirectory $ProjectRoot -RedirectStandardOutput $WebLog -RedirectStandardError $WebErrorLog -WindowStyle Hidden -PassThru
@{ api_pid = $Api.Id; frontend_pid = $Web.Id } | ConvertTo-Json | Set-Content -Encoding UTF8 $PidFile

Write-Host "Role4 API : http://127.0.0.1:8080"
Write-Host "Game page : http://127.0.0.1:5500/index.html"

# Wait until /health is ready (up to 15 seconds)
$ready = $false
$deadline = (Get-Date).AddSeconds(15)
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8080/health" -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {
        Start-Sleep -Milliseconds 400
    }
}

if (-not $ready) {
    Write-Host "WARN: API not ready within 15 seconds. Opening browser anyway." -ForegroundColor Yellow
} else {
    Write-Host "API is ready. Launching browser..."
}

# Cache-busting URL to bypass stale cache
$cacheBuster = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$gameUrl = "http://127.0.0.1:5500/index.html?v=$cacheBuster"

# Try Chrome or Edge in incognito/private first
$openedIncognito = $false
$browsers = @(
    @{ path = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe";        args = @("--incognito", $gameUrl) },
    @{ path = "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe"; args = @("--incognito", $gameUrl) },
    @{ path = "$env:LocalAppData\Google\Chrome\Application\chrome.exe";         args = @("--incognito", $gameUrl) },
    @{ path = "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe";       args = @("--inprivate", $gameUrl) },
    @{ path = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe";args = @("--inprivate", $gameUrl) }
)
foreach ($b in $browsers) {
    if (Test-Path -LiteralPath $b.path) {
        try {
            Start-Process -FilePath $b.path -ArgumentList $b.args | Out-Null
            $openedIncognito = $true
            break
        } catch {}
    }
}

if (-not $openedIncognito) {
    # Fallback to default browser
    Start-Process $gameUrl
}

Write-Host ""
Write-Host "Stop the game: run scripts\\stop_local_game.ps1 or double-click 停止游戏.bat"
