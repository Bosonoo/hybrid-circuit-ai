# A text-only local trial of the private COMMONROOM checkpoint. No shell tools or logging for the model.
[CmdletBinding()]
param(
    [string]$Trials = $env:CIRCUIT_V2_HOME,
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'),
    [ValidateRange(1,3)][int]$Seed = 1,
    [ValidateRange(1,384)][int]$Limit = 128,
    [switch]$Demo
)

$ErrorActionPreference = 'Stop'
if (-not $Trials -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Supply -Trials with the private trial root and -Python with a local PyTorch and tokenizers environment.'
}
$CheckDir = Join-Path $Trials "v2commonroom$Seed"
foreach ($Filename in @('companion.json','companion.pt')) {
    if (-not (Test-Path -LiteralPath (Join-Path $CheckDir $Filename) -PathType Leaf)) {
        throw 'This start needs its own companion checkpoint and receipt. No model is downloaded.'
    }
}
$Program = Join-Path $PSScriptRoot 'commonroom_chat.py'
$Mode = if ($Demo) { 'demo' } else { 'talk' }
Write-Host 'Checking the offline checkpoint. The first load may take a moment.'
& $Python -I -B $Program $Trials --seed $Seed --limit $Limit --mode $Mode
if ($LASTEXITCODE -ne 0) { throw 'The companion stopped. Check the environment and the private checksum receipt.' }
