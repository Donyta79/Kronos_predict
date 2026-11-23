Set-Location "D:\PROJECTS\Kronos"
$Host.UI.RawUI.WindowTitle = "Kronos Bot 24/7"

# Tá»± Ä‘á»™ng tÃ¬m Ä‘Ãºng python.exe cá»§a mÃ´i trÆ°á»ng Conda (Kronos hoáº·c Anaconda base)
$Candidates = @(
    "$env:USERPROFILE\anaconda3\envs\Kronos\python.exe",
    "$env:USERPROFILE\miniconda3\envs\Kronos\python.exe",
    "C:\ProgramData\anaconda3\envs\Kronos\python.exe",
    "C:\ProgramData\miniconda3\envs\Kronos\python.exe",
    "D:\PROJECTS\Kronos\.venv\Scripts\python.exe",
    "$env:USERPROFILE\anaconda3\python.exe",
    "$env:USERPROFILE\miniconda3\python.exe"
)
$PythonExe = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1

while ($true) {
    if ($PythonExe) {
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting Kronos via: $PythonExe" -ForegroundColor Green
        & $PythonExe .\webui\run.py
    } else {
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting Kronos via conda run..." -ForegroundColor Green
        conda run --no-capture-output -n Kronos python .\webui\run.py
    }
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Bot stopped/crashed. Restarting in 5 seconds..." -ForegroundColor Yellow
    Start-Sleep -Seconds 5
}
