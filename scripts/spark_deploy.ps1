<#
.SYNOPSIS
  One-command HELIX deploy to the DGX Spark from Windows.
.DESCRIPTION
  Prompts for the Spark sudo password (or uses $env:HELIX_SUDO_PASS), pulls
  the checkout, then runs scripts/spark_deploy.sh remotely. The password is
  sent over ssh stdin, never written to disk or the command line.
.EXAMPLE
  ./scripts/spark_deploy.ps1              # update HELIX + autonomy
  ./scripts/spark_deploy.ps1 -Model       # also install/restart the model server
  ./scripts/spark_deploy.ps1 -NoPull      # deploy the current remote checkout
#>
param(
  [switch]$Model,
  [switch]$NoPull,
  [string]$SshHost = "nathanPC"
)
$ErrorActionPreference = "Stop"

$pass = $env:HELIX_SUDO_PASS
if (-not $pass) {
  $secure = Read-Host -AsSecureString "Spark sudo password for nollspark"
  $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
  try { $pass = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
  finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

$flags = @()
if ($NoPull) { $flags += "--no-pull" }
if ($Model) { $flags += "--model" }
$remote = 'cd $HOME/helix && git pull --ff-only && bash scripts/spark_deploy.sh ' + ($flags -join ' ')

Write-Host "deploying HELIX to $SshHost ..." -ForegroundColor Cyan
$pass | ssh $SshHost $remote
if ($LASTEXITCODE -ne 0) { throw "deploy failed (ssh exit $LASTEXITCODE)" }
