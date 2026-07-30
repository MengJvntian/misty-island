$ErrorActionPreference = "SilentlyContinue"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PidFile = Join-Path (Join-Path $ProjectRoot "runtime") "local_game.pids.json"

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "No local game process file found."
    exit 0
}

$Pids = Get-Content -Raw -Encoding UTF8 $PidFile | ConvertFrom-Json
foreach ($Id in @($Pids.api_pid, $Pids.frontend_pid)) {
    if ($Id) { Stop-Process -Id ([int]$Id) -Force }
}
foreach ($port in @(18080)) {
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
Remove-Item -LiteralPath $PidFile -Force
Write-Host "Local game stopped. Runtime save files were kept."
