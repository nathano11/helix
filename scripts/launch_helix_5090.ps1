<#
.SYNOPSIS
  1-click Windows RTX 5090 launcher for HELIX compressed model server + HELIX UI.
.DESCRIPTION
  Starts scripts/serve_compressed_5090.py on 127.0.0.1:8000 using the Blackwell
  venv (C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe), waits for
  /health, starts the HELIX web UI on http://127.0.0.1:8094/, and opens the
  default browser. Use -DryRun for safe zero-GPU validation.
.EXAMPLE
  ./scripts/launch_helix_5090.ps1 -ModelDir D:\models\Qwen4-35B-A3B-E8
  ./scripts/launch_helix_5090.ps1 -DryRun
#>
param(
    [string]$PythonExe = "C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe",
    [string]$ModelDir = "",
    [string]$OmniCheckpoint = "",
    [ValidateSet("fractal100m", "e8kv")]
    [string]$KvMode = "fractal100m",
    [ValidateSet("10b", "1b", "100m")]
    [string]$KvTier = "10b",
    [string]$Device = "auto",
    [string]$ModelHost = "127.0.0.1",
    [int]$ModelPort = 8000,
    [string]$UiHost = "127.0.0.1",
    [int]$UiPort = 8094,
    [string]$ModelId = "qwen4-35b-a3b",
    [string]$StateDir = "",
    [int]$HealthTimeoutSec = 120,
    [switch]$SkipVerify,
    [switch]$AdaptiveRouter,
    [switch]$NoBrowser,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ServerScript = Join-Path $RepoRoot "scripts\serve_compressed_5090.py"

if (-not $StateDir) {
    $StateDir = Join-Path $RepoRoot "state\local-5090"
}

if (-not $ModelDir) {
    $Candidates = @(
        "D:\models\Qwen4-35B-A3B-E8",
        (Join-Path $RepoRoot "state\compressed\Qwen4-35B-A3B-E8")
    )
    foreach ($Cand in $Candidates) {
        if (Test-Path -LiteralPath $Cand -PathType Container) {
            $ModelDir = $Cand
            break
        }
    }
    if (-not $ModelDir) {
        $ModelDir = $Candidates[0]
    }
}

if (-not $OmniCheckpoint) {
    $OmniCandidates = @(
        (Join-Path $RepoRoot "state\release\helix-unified-omni-qwen4-35b-a3b"),
        (Join-Path $RepoRoot "state\release\helix-unified-omni-1.5b")
    )
    foreach ($OmniCand in $OmniCandidates) {
        if (Test-Path -LiteralPath (Join-Path $OmniCand "unified_omni_config.json") -PathType Leaf) {
            $OmniCheckpoint = $OmniCand
            break
        }
    }
}

$ModelUrl = "http://${ModelHost}:${ModelPort}"
$ModelHealthUrl = "${ModelUrl}/health"
$UiUrl = "http://${UiHost}:${UiPort}/"
$UiHealthUrl = "http://${UiHost}:${UiPort}/health"

$ModelArgs = @(
    "-B",
    $ServerScript,
    "--model-dir", $ModelDir,
    "--host", $ModelHost,
    "--port", "$ModelPort",
    "--device", $Device,
    "--kv-mode", $KvMode,
    "--kv-tier", $KvTier,
    "--model-id", $ModelId
)
if ($OmniCheckpoint) {
    $ModelArgs += @("--omni-checkpoint", $OmniCheckpoint)
}
if ($SkipVerify) {
    $ModelArgs += "--skip-verify"
}
if ($AdaptiveRouter) {
    $ModelArgs += "--adaptive-router"
}

$UiArgs = @(
    "-B",
    "-m", "qwen_learning",
    "--state", $StateDir,
    "--base-url", $ModelUrl,
    "--model", $ModelId,
    "serve",
    "--host", $UiHost,
    "--port", "$UiPort"
)

if ($DryRun) {
    [PSCustomObject]@{
        mode = "dry_run"
        launcher = "launch_helix_5090"
        repo_root = $RepoRoot
        python_exe = $PythonExe
        python_exists = (Test-Path -LiteralPath $PythonExe -PathType Leaf)
        model_server = [PSCustomObject]@{
            script = $ServerScript
            args = $ModelArgs
            url = $ModelUrl
            health_url = $ModelHealthUrl
            model_dir = $ModelDir
            model_dir_exists = (Test-Path -LiteralPath $ModelDir -PathType Container)
            omni_checkpoint = $OmniCheckpoint
            kv_mode = $KvMode
            kv_tier = $KvTier
            device = $Device
            model_id = $ModelId
        }
        ui_server = [PSCustomObject]@{
            module = "qwen_learning"
            args = $UiArgs
            url = $UiUrl
            health_url = $UiHealthUrl
            state_dir = $StateDir
        }
        open_browser = (-not $NoBrowser)
    } | ConvertTo-Json -Depth 5
    exit 0
}

function Wait-HttpHealth {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][System.Diagnostics.Process]$Process,
        [Parameter(Mandatory = $true)][string]$Label,
        [int]$TimeoutSec = 60
    )
    $Deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $Deadline) {
        if ($Process.HasExited) {
            throw "$Label exited early with code $($Process.ExitCode)"
        }
        try {
            $Resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($Resp.StatusCode -ge 200 -and $Resp.StatusCode -lt 300) {
                return $true
            }
        } catch {
            # Still starting up.
        }
        Start-Sleep -Milliseconds 500
    }
    throw "Timed out after ${TimeoutSec}s waiting for $Label at $Url"
}

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Blackwell Python interpreter not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $ServerScript -PathType Leaf)) {
    throw "Compressed model server script not found: $ServerScript"
}
if (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    throw "Compressed model directory not found: $ModelDir (pass -ModelDir <path>)"
}
if (-not (Test-Path -LiteralPath $StateDir -PathType Container)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

$ModelProc = $null
$UiProc = $null

try {
    Write-Host "[helix-5090] Starting compressed model server on $ModelUrl (kv=$KvMode, tier=$KvTier, device=$Device) ..." -ForegroundColor Cyan
    $ModelProc = Start-Process -FilePath $PythonExe -ArgumentList $ModelArgs -WorkingDirectory $RepoRoot -PassThru -NoNewWindow
    Wait-HttpHealth -Url $ModelHealthUrl -Process $ModelProc -Label "compressed model server" -TimeoutSec $HealthTimeoutSec | Out-Null
    Write-Host "[helix-5090] Model server ready (PID $($ModelProc.Id)): $ModelHealthUrl" -ForegroundColor Green

    Write-Host "[helix-5090] Starting HELIX UI on $UiUrl ..." -ForegroundColor Cyan
    $UiProc = Start-Process -FilePath $PythonExe -ArgumentList $UiArgs -WorkingDirectory $RepoRoot -PassThru -NoNewWindow
    Wait-HttpHealth -Url $UiHealthUrl -Process $UiProc -Label "HELIX UI" -TimeoutSec 45 | Out-Null
    Write-Host "[helix-5090] HELIX UI ready (PID $($UiProc.Id)): $UiUrl" -ForegroundColor Green

    if (-not $NoBrowser) {
        Start-Process $UiUrl | Out-Null
    }

    Write-Host "[helix-5090] Running. Press Ctrl+C to stop both servers." -ForegroundColor Yellow
    while (-not $ModelProc.HasExited -and -not $UiProc.HasExited) {
        Start-Sleep -Seconds 1
    }
    if ($ModelProc.HasExited) {
        throw "Model server stopped with exit code $($ModelProc.ExitCode)"
    }
    if ($UiProc.HasExited) {
        throw "HELIX UI stopped with exit code $($UiProc.ExitCode)"
    }
} finally {
    if ($UiProc -and -not $UiProc.HasExited) {
        Write-Host "[helix-5090] Stopping HELIX UI (PID $($UiProc.Id)) ..." -ForegroundColor DarkYellow
        Stop-Process -Id $UiProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($ModelProc -and -not $ModelProc.HasExited) {
        Write-Host "[helix-5090] Stopping model server (PID $($ModelProc.Id)) ..." -ForegroundColor DarkYellow
        Stop-Process -Id $ModelProc.Id -Force -ErrorAction SilentlyContinue
    }
}
