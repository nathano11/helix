param([int]$Port = 8092)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -B -m qwen_learning --state "$PSScriptRoot\state" serve --port $Port
