# Bardin Chat — запуск на Windows одной командой:
#   powershell -ExecutionPolicy Bypass -File .\start-windows.ps1
# Использует Docker, если он установлен; иначе запускает локально через Python.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$docker = Get-Command docker -ErrorAction SilentlyContinue
if ($docker) {
    Write-Host "[Bardin Chat] Запускаю через Docker..."
    docker compose pull
    if ($LASTEXITCODE -ne 0) { docker compose build }
    docker compose up -d
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[Bardin Chat] Не удалось запустить контейнер. Проверьте, что Docker Desktop запущен."
        exit 1
    }
    Start-Sleep -Seconds 3
    $url = "http://localhost:8787"
    Write-Host "[Bardin Chat] Приложение доступно: $url"
    $edgePath = @(
        "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $edgePath) {
        $edgeCmd = Get-Command msedge -ErrorAction SilentlyContinue
        if ($edgeCmd) { $edgePath = $edgeCmd.Source }
    }
    if ($edgePath) { Start-Process $edgePath "--app=$url" } else { Start-Process $url }
    exit 0
}

Write-Host "[Bardin Chat] Docker не найден — запускаю локально через Python..."
& "$PSScriptRoot\run-local.bat"
