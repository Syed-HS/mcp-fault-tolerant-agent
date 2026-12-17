$ErrorActionPreference = "Stop"

$repoRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
$frontendDir = Join-Path $repoRoot "frontend"

if (-not (Test-Path $py)) {
    throw "Virtual environment Python not found at: $py"
}
if (-not (Test-Path (Join-Path $frontendDir "package.json"))) {
    throw "Frontend package.json not found at: $frontendDir"
}

# Stop any leftover listeners on ports 8000 or 5173 before starting
Get-NetTCPConnection -LocalPort 8000,5173 -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique |
    ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }

Write-Host "[2/3] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $py `
    -ArgumentList "-m", "uvicorn", "backend.api.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $repoRoot `
    -PassThru `
    -NoNewWindow

Start-Sleep -Seconds 2

Write-Host "[3/3] Starting Vite frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
$frontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" `
    -WorkingDirectory $frontendDir `
    -PassThru `
    -NoNewWindow

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173" | Out-Null

Write-Host ""
Write-Host "Both servers are running in this terminal. Press Ctrl+C to stop both." -ForegroundColor Green
try {
    $runningPids = @($backendProc, $frontendProc) |
        Where-Object { $_ -ne $null -and -not $_.HasExited } |
        ForEach-Object { $_.Id }

    if ($runningPids.Count -gt 0) {
        Wait-Process -Id $runningPids
    } else {
        Write-Warning "Neither server process stayed running; check startup output above."
    }
} finally {
    foreach ($p in @($backendProc, $frontendProc)) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "Stopped backend and frontend." -ForegroundColor Yellow
}
