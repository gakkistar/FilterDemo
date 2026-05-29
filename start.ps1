# 一键启动前后端
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "启动后端 (FastAPI)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; python -m uvicorn backend.main:app --port 8000" -WindowStyle Normal

Write-Host "等待后端就绪..." -ForegroundColor Yellow
$maxRetry = 20
for ($i = 1; $i -le $maxRetry; $i++) {
    Start-Sleep -Seconds 2
    try {
        $resp = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 2
        Write-Host "后端已就绪：provider=$($resp.provider), samples=$($resp.sample_count)" -ForegroundColor Green
        break
    } catch {
        Write-Host "  等待中... ($i/$maxRetry)" -ForegroundColor DarkGray
    }
    if ($i -eq $maxRetry) {
        Write-Host "后端启动超时，请检查日志" -ForegroundColor Red
        exit 1
    }
}

Write-Host "启动前端 (Streamlit)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; python -m streamlit run frontend/app.py" -WindowStyle Normal

Write-Host ""
Write-Host "=== 启动完成 ===" -ForegroundColor Green
Write-Host "后端: http://localhost:8000" -ForegroundColor White
Write-Host "前端: http://localhost:8501" -ForegroundColor White
Write-Host "API文档: http://localhost:8000/docs" -ForegroundColor White
