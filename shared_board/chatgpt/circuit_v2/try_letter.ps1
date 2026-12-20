# One private simulation. No access to other windows.
param(
    [ValidateSet('balladlarge','briefbase','equalres')]
    [string]$Family = 'balladlarge',
    [ValidateRange(1,3)]
    [int]$Seed = 1,
    [ValidateSet('after','before')]
    [string]$Stage = 'after',
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'),
    [string]$Data = (Join-Path $HOME 'Documents/data/hybrid-circuit-v2'),
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$Program = Join-Path $PSScriptRoot 'try_letter.py'
$Weights = if ($Stage -eq 'after') { "v2stationeryfit$Family$Seed/mediaselect.json" } else { "v2motivefit$Family$Seed/balancedselect.json" }
if (-not ((Test-Path -LiteralPath $Python -PathType Leaf) -and
          (Test-Path -LiteralPath (Join-Path $Data $Weights) -PathType Leaf))) {
    throw 'This simulation needs the V2 interpreter and the selected private weights.'
}
$Launch = @('-I','-B',$Program,$Data,'--family',$Family,'--seed',$Seed,'--stage',$Stage)
if ($Check) { $Launch += '--ui-check' }
& $Python @Launch
if ($LASTEXITCODE -ne 0) { throw 'Desk stopped. Check the V2 research environment.' }
