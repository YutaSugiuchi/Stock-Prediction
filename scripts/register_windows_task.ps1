<#
.SYNOPSIS
    Register or remove a Windows Task Scheduler job that runs the Phase 3
    daily paper-trading & Discord notification pipeline every weekday at 15:45.
.EXAMPLE
    .\scripts\register_windows_task.ps1
    .\scripts\register_windows_task.ps1 -RunTime "16:00"
    .\scripts\register_windows_task.ps1 -Unregister
#>
param(
    [string]$TaskName = "JPSwingAI_DailyPaperTrade",
    [string]$RunTime = "15:45",
    [switch]$Unregister
)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot "venv2\Scripts\python.exe"
$ScriptPath = Join-Path $RepoRoot "scripts\run_daily_paper.py"

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Unregistered scheduled task: $TaskName"
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found: $PythonExe"
    exit 1
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "`"$ScriptPath`"" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday `
    -At $RunTime

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "JP Swing AI daily market update, LLM Hard Veto, SQLite paper account update, and Discord report." `
    -Force | Out-Null

Write-Output "Registered Windows Scheduled Task '$TaskName' (Mon-Fri at $RunTime)."
Write-Output "Verify with: Get-ScheduledTask -TaskName $TaskName"
