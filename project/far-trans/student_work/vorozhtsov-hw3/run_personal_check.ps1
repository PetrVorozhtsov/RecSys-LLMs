param([string]$DataDir = (Join-Path $PSScriptRoot '..\..\hw 8\data\FAR-Trans'))
$ErrorActionPreference = 'Stop'
$verificationPython = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
if (-not (Test-Path -LiteralPath $verificationPython -PathType Leaf)) {
    throw 'Set verificationPython to a Python 3.11+ interpreter installed on this computer.'
}
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runOutput = Join-Path $PSScriptRoot "validation\personal_$runStamp"
& $verificationPython -X utf8 (Join-Path $PSScriptRoot 'student_verify.py') --data-dir $DataDir --full-audit --output-dir $runOutput
if ($LASTEXITCODE -ne 0) { throw "Verification failed. Inspect $runOutput" }
Write-Host "Open $runOutput\sample20_worksheet.csv and record your own calculation and observations."
