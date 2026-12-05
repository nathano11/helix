$ErrorActionPreference='Stop'
Write-Host 'Opening the private Spark tunnel on localhost:18091. Keep this window open.'
ssh -N -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18091:127.0.0.1:8091 nollspark@spark-a2c8.local
exit $LASTEXITCODE
