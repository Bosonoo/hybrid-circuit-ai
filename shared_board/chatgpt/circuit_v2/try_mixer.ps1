# Text only. Does not transmit, capture a screen, open documents or save interactive replies.
[CmdletBinding()]
param(
    [string]$Inputs = (Join-Path $HOME 'Documents/data/hybrid-circuit-v2'),
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'),
    [ValidateRange(1,3)][int]$Seed = 1,
    [ValidateSet('focus','field','mixed','late')][string]$Arm = 'focus',
    [switch]$Demo
)
$ErrorActionPreference = 'Stop'
$Tag = $Arm + $Seed
$Private = Join-Path $Inputs "v2mixingstudio/$Tag"
$ScriptPath = Join-Path $PSScriptRoot 'mixing_studio.py'
foreach ($File in @($Python, $ScriptPath, (Join-Path $Private 'companion.pt'), (Join-Path $Private 'companion.json'))) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) {
        throw 'This trial requires its verified local weights and Python environment. Nothing was downloaded.'
    }
}
$Action = if ($Demo) { 'demo' } else { 'talk' }
Write-Host 'Checking the local text model. This research version can mix up names and requests.'
& $Python -I -B $ScriptPath $Inputs $Action "$Seed/$Arm"
if ($LASTEXITCODE -ne 0) { throw 'The research session ended early. Check the local model receipt and version.' }
