<#
.SYNOPSIS
  1-click Windows launcher for remote HELIX on DGX Spark over NVIDIA Sync SSH.
.DESCRIPTION
  Connects to the DGX Spark via NVIDIA Sync SSH (nathanPC / 192.168.68.63 using
  C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\nvsync.key),
  ensures remote HELIX is healthy on :8094, forwards localhost:8094 -> Spark:8094,
  and opens http://127.0.0.1:8094/ in the default browser. Use -DryRun for safe
  offline validation.
.EXAMPLE
  ./scripts/launch_helix_spark.ps1
  ./scripts/launch_helix_spark.ps1 -UseFallbackIp
  ./scripts/launch_helix_spark.ps1 -DryRun
#>
param(
    [string]$SshHost = "nathanPC",
    [string]$FallbackIp = "192.168.68.63",
    [string]$RemoteUser = "nollspark",
    [string]$KeyPath = "C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\nvsync.key",
    [string]$SshConfigPath = "C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\ssh_config",
    [int]$LocalPort = 8094,
    [int]$RemotePort = 8094,
    [string]$RemoteRepo = "~/helix",
    [int]$HealthTimeoutSec = 45,
    [switch]$UseFallbackIp,
    [switch]$SkipRemoteCheck,
    [switch]$NoBrowser,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Build-SshBaseArgs {
    param(
        [string]$Target,
        [bool]$UseConfigFile
    )
    $ArgsList = @(
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3"
    )
    if ($UseConfigFile -and $SshConfigPath -and (Test-Path -LiteralPath $SshConfigPath -PathType Leaf)) {
        $ArgsList += @("-F", $SshConfigPath)
    }
    if ($KeyPath -and (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
        $ArgsList += @("-i", $KeyPath)
    }
    return ,$ArgsList
}

$Target = if ($UseFallbackIp) { "${RemoteUser}@${FallbackIp}" } else { $SshHost }
$UseConfig = (-not $UseFallbackIp)
$BaseArgs = Build-SshBaseArgs -Target $Target -UseConfigFile $UseConfig

$ForwardSpec = "127.0.0.1:${LocalPort}:127.0.0.1:${RemotePort}"
$TunnelArgs = @() + $BaseArgs + @(
    "-o", "ExitOnForwardFailure=yes",
    "-N",
    "-L", $ForwardSpec,
    $Target
)

$RemoteEnsureCmd = "bash ${RemoteRepo}/scripts/nvidia_sync_helix.sh --ensure-only --port ${RemotePort}"
$PreflightArgs = @() + $BaseArgs + @(
    "-o", "ConnectTimeout=10",
    $Target,
    $RemoteEnsureCmd
)

$LocalUrl = "http://127.0.0.1:${LocalPort}/"
$HealthUrl = "http://127.0.0.1:${LocalPort}/health"

if ($DryRun) {
    [PSCustomObject]@{
        mode = "dry_run"
        launcher = "launch_helix_spark"
        ssh_host = $SshHost
        fallback_ip = $FallbackIp
        remote_user = $RemoteUser
        target = $Target
        key_path = $KeyPath
        key_exists = (Test-Path -LiteralPath $KeyPath -PathType Leaf)
        ssh_config_path = $SshConfigPath
        ssh_config_exists = (Test-Path -LiteralPath $SshConfigPath -PathType Leaf)
        local_port = $LocalPort
        remote_port = $RemotePort
        forward_spec = $ForwardSpec
        local_url = $LocalUrl
        health_url = $HealthUrl
        remote_ensure_cmd = $RemoteEnsureCmd
        skip_remote_check = [bool]$SkipRemoteCheck
        tunnel_args = $TunnelArgs
        preflight_args = $PreflightArgs
        open_browser = (-not $NoBrowser)
    } | ConvertTo-Json -Depth 5
    exit 0
}

$SshExe = (Get-Command ssh -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
    throw "NVIDIA Sync SSH key not found: $KeyPath"
}

if (-not $SkipRemoteCheck) {
    Write-Host "[helix-spark] Checking remote HELIX service on $Target (port $RemotePort) ..." -ForegroundColor Cyan
    & $SshExe @PreflightArgs
    if ($LASTEXITCODE -ne 0 -and -not $UseFallbackIp) {
        Write-Host "[helix-spark] Primary host '$SshHost' failed (exit $LASTEXITCODE); retrying fallback ${RemoteUser}@${FallbackIp} ..." -ForegroundColor Yellow
        $Target = "${RemoteUser}@${FallbackIp}"
        $BaseArgs = Build-SshBaseArgs -Target $Target -UseConfigFile $false
        $TunnelArgs = @() + $BaseArgs + @(
            "-o", "ExitOnForwardFailure=yes",
            "-N",
            "-L", $ForwardSpec,
            $Target
        )
        $PreflightArgs = @() + $BaseArgs + @(
            "-o", "ConnectTimeout=10",
            $Target,
            $RemoteEnsureCmd
        )
        & $SshExe @PreflightArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Remote HELIX preflight failed on $Target (ssh exit $LASTEXITCODE)"
    }
}

$TunnelProc = $null
try {
    Write-Host "[helix-spark] Opening SSH tunnel $ForwardSpec -> $Target ..." -ForegroundColor Cyan
    $TunnelProc = Start-Process -FilePath $SshExe -ArgumentList $TunnelArgs -PassThru -NoNewWindow

    $Deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
    $Ready = $false
    while ((Get-Date) -lt $Deadline) {
        if ($TunnelProc.HasExited) {
            throw "SSH tunnel exited early with code $($TunnelProc.ExitCode)"
        }
        try {
            $Resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 3
            if ($Resp.StatusCode -ge 200 -and $Resp.StatusCode -lt 300) {
                $Ready = $true
                break
            }
        } catch {
            # Waiting for tunnel forward to become active.
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $Ready) {
        throw "Timed out after ${HealthTimeoutSec}s waiting for $HealthUrl over SSH tunnel"
    }

    Write-Host "[helix-spark] Tunnel ready (PID $($TunnelProc.Id)): $LocalUrl" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $LocalUrl | Out-Null
    }

    Write-Host "[helix-spark] Forwarding active. Press Ctrl+C to close tunnel." -ForegroundColor Yellow
    Wait-Process -Id $TunnelProc.Id
} finally {
    if ($TunnelProc -and -not $TunnelProc.HasExited) {
        Write-Host "[helix-spark] Closing SSH tunnel (PID $($TunnelProc.Id)) ..." -ForegroundColor DarkYellow
        Stop-Process -Id $TunnelProc.Id -Force -ErrorAction SilentlyContinue
    }
}
