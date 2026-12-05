param([int]$Port=8092,[ValidateSet('WSL','Spark')][string]$Backend='WSL')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$base = if($Backend -eq 'Spark'){'http://127.0.0.1:18091'}else{'http://127.0.0.1:8091'}
$state = if($Backend -eq 'Spark'){'state-spark'}else{'state-live'}
$healthy=Invoke-RestMethod "$base/health" -TimeoutSec 5
if($healthy.status -ne 'ok'){throw "$Backend model is not ready."}
python -B -m qwen_learning --state "$PSScriptRoot\$state" --base-url $base --model qwen4-35b-a3b serve --port $Port
exit $LASTEXITCODE
