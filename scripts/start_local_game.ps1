$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$MinimumPythonMajor = 3
$MinimumPythonMinor = 10

function Add-PythonToCurrentPath {
    param([Parameter(Mandatory = $true)][string]$PythonPath)
    $pythonDir = Split-Path -Parent $PythonPath
    $scriptsDir = Join-Path $pythonDir "Scripts"
    $parts = @($pythonDir, $scriptsDir) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
    foreach ($part in $parts) {
        if (($env:Path -split ';') -notcontains $part) {
            $env:Path = "$part;$env:Path"
        }
    }
}

function Test-PythonUsable {
    param([Parameter(Mandatory = $true)][string]$PythonPath)
    try {
        $versionOutput = & $PythonPath -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'); raise SystemExit(0 if sys.version_info >= ($MinimumPythonMajor, $MinimumPythonMinor) else 64)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $versionOutput) {
            return $true
        }
        if ($versionOutput) {
            Write-Host "Ignoring Python $versionOutput at $PythonPath; Python $MinimumPythonMajor.$MinimumPythonMinor or newer is required." -ForegroundColor DarkYellow
        }
        return $false
    } catch {
        return $false
    }
}

function Resolve-GamePython {
    $candidates = New-Object System.Collections.Generic.List[string]

    foreach ($cmd in @("python", "python3", "py")) {
        try {
            $found = Get-Command $cmd -ErrorAction Stop
            if ($found.Source) { $candidates.Add($found.Source) }
        } catch {}
    }

    $knownRoots = @(
        (Join-Path $env:LocalAppData "Programs\Python"),
        "C:\Program Files\Python312",
        "C:\Program Files\Python311",
        "C:\Program Files\Python310",
        "C:\Python312",
        "C:\Python311",
        "C:\Python310"
    )

    foreach ($root in $knownRoots) {
        if (Test-Path -LiteralPath $root) {
            Get-ChildItem -Path $root -Filter python.exe -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
                $candidates.Add($_.FullName)
            }
        }
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-PythonUsable -PythonPath $candidate) {
            Add-PythonToCurrentPath -PythonPath $candidate
            return $candidate
        }
    }

    Write-Host "No usable Python installation was found." -ForegroundColor Yellow
    Write-Host "The game needs Python $MinimumPythonMajor.$MinimumPythonMinor or newer to start the local backend and prepare llama.cpp/model files." -ForegroundColor Yellow

    $winget = $null
    try { $winget = (Get-Command winget -ErrorAction Stop).Source } catch {}

    if ($winget) {
        Write-Host "Trying to install Python 3.12 with winget..." -ForegroundColor Yellow
        Write-Host "If winget is broken on this computer, the script will open the official Python download page instead." -ForegroundColor DarkYellow
        try {
            & $winget install --id Python.Python.3.12 -e --scope user --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) {
                Write-Host "winget returned exit code $LASTEXITCODE." -ForegroundColor DarkYellow
            }
        } catch {
            Write-Host "winget install failed: $($_.Exception.Message)" -ForegroundColor DarkYellow
        }

        $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $env:Path = "$machinePath;$userPath;$env:Path"

        $installedCandidates = @(
            (Join-Path $env:LocalAppData "Programs\Python\Python312\python.exe"),
            (Join-Path $env:LocalAppData "Microsoft\WindowsApps\python.exe")
        )
        foreach ($candidate in $installedCandidates) {
            if ((Test-Path -LiteralPath $candidate) -and (Test-PythonUsable -PythonPath $candidate)) {
                Add-PythonToCurrentPath -PythonPath $candidate
                return $candidate
            }
        }
    }

    Write-Host ""
    Write-Host "Automatic Python installation did not complete." -ForegroundColor Red
    Write-Host "Please install Python manually, then run 启动游戏.bat again." -ForegroundColor Yellow
    Write-Host "Important: during installation, check 'Add python.exe to PATH'." -ForegroundColor Yellow
    Start-Process "https://www.python.org/downloads/windows/"
    throw "Python is required."
}

$RuntimeDir = Join-Path $ProjectRoot "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$PidFile = Join-Path $RuntimeDir "local_game.pids.json"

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

foreach ($port in @(8080, 5500, 18080)) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
        foreach ($c in $conns) {
            try { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue } catch {}
        }
    } catch {}
}

Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -like (Join-Path $ProjectRoot "runtime\llama.cpp\*")
} | ForEach-Object {
    try { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } catch {}
}

$Python = Resolve-GamePython
Write-Host "Using Python: $Python" -ForegroundColor Green

Write-Host "Checking model configuration and preparing local files if needed..." -ForegroundColor Yellow
& $Python -m game.llm.preflight --prepare
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Model configuration or preparation failed. Game startup stopped." -ForegroundColor Red
    Write-Host "See the failed download source above. For runtime, set LLM_EXECUTABLE_PATH in .env. For GGUF, use models\ or update config\model.json." -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting the configured model runtime..."
& $Python -m game.llm.preflight --start-server
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Persistent llama-server startup failed. Game startup stopped." -ForegroundColor Red
    Write-Host "Check runtime\llama_server.error.log for llama.cpp details." -ForegroundColor Yellow
    exit 1
}

$ApiLog = Join-Path $RuntimeDir "local_api.log"
$ApiErrorLog = Join-Path $RuntimeDir "local_api.error.log"
$WebLog = Join-Path $RuntimeDir "local_frontend.log"
$WebErrorLog = Join-Path $RuntimeDir "local_frontend.error.log"
$env:ROLE4_AUTO_LOAD_SNAPSHOT = "1"

$Api = Start-Process -FilePath $Python -ArgumentList @("-m", "game.server") -WorkingDirectory $ProjectRoot -RedirectStandardOutput $ApiLog -RedirectStandardError $ApiErrorLog -WindowStyle Hidden -PassThru
$Web = Start-Process -FilePath $Python -ArgumentList @("-m", "http.server", "5500", "--directory", "frontend") -WorkingDirectory $ProjectRoot -RedirectStandardOutput $WebLog -RedirectStandardError $WebErrorLog -WindowStyle Hidden -PassThru
@{ api_pid = $Api.Id; frontend_pid = $Web.Id } | ConvertTo-Json | Set-Content -Encoding UTF8 $PidFile

Write-Host "Role4 API : http://127.0.0.1:8080"
Write-Host "Game page : http://127.0.0.1:5500/index.html"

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

$cacheBuster = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$gameUrl = "http://127.0.0.1:5500/index.html?v=$cacheBuster"

$openedIncognito = $false
$browsers = @(
    @{ path = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe";         args = @("--incognito", $gameUrl) },
    @{ path = "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe";  args = @("--incognito", $gameUrl) },
    @{ path = "$env:LocalAppData\Google\Chrome\Application\chrome.exe";         args = @("--incognito", $gameUrl) },
    @{ path = "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe";        args = @("--inprivate", $gameUrl) },
    @{ path = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"; args = @("--inprivate", $gameUrl) }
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
    Start-Process $gameUrl
}

Write-Host ""
Write-Host "Stop the game: run scripts\stop_local_game.ps1 or double-click 停止游戏.bat"

