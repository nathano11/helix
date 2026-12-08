param(
    [string]$SparkHost = "nathanPC",
    [int]$IntervalMinutes = 30,
    [string]$TaskName = "HELIX-NodeA-Sync",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = (Get-Command python -ErrorAction Stop).Source
$SyncScript = Join-Path $RepoRoot "scripts\sync_repo_and_spark.py"
$ArgList = "-B `"$SyncScript`" full-sync --spark-host $SparkHost --execute"

if ($DryRun) {
    [PSCustomObject]@{
        task_name = $TaskName
        interval_minutes = $IntervalMinutes
        python = $PythonExe
        arguments = $ArgList
        working_directory = $RepoRoot
    } | ConvertTo-Json -Depth 4
    exit 0
}

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument $ArgList -WorkingDirectory $RepoRoot
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Description "HELIX Node A -> remote + Spark fast-forward repo, SHA-256 artifact, and Node B learner sync" -Force | Out-Null
Write-Host "Registered scheduled task '$TaskName' every $IntervalMinutes minutes -> $SparkHost"
