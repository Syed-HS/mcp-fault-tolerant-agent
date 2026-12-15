param(
    [switch]$TestOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
Set-Location $repoRoot

$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Virtual environment not found at $py"
}

Write-Host "[1/3] Checking frontend TypeScript & production build..." -ForegroundColor Cyan
Push-Location (Join-Path $repoRoot "frontend")
try {
    npx tsc --noEmit
    npm run build
} finally {
    Pop-Location
}

if ($TestOnly) {
    Write-Host "[2/3] Running pytest suite..." -ForegroundColor Cyan
    & $py -m pytest -v
    Write-Host "[3/3] TestOnly check passed." -ForegroundColor Green
    exit 0
}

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
    -WorkingDirectory (Join-Path $repoRoot "frontend") `
    -PassThru `
    -NoNewWindow

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173" | Out-Null

Write-Host ""
Write-Host "Both servers are running in this terminal. Press Ctrl+C to stop both." -ForegroundColor Green
try {
    Wait-Process -Id @($backendProc.Id, $frontendProc.Id)
} finally {
    foreach ($p in @($backendProc, $frontendProc)) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "Stopped backend and frontend." -ForegroundColor Yellow
}
