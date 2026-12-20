# Private in-memory simulation. Run on Windows with the V2 research environment.
param(
    [ValidateSet('balladlarge','briefbase','equalres')]
    [string]$Family = 'balladlarge',
    [ValidateRange(1,3)]
    [int]$Seed = 1,
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'),
    [string]$Data = (Join-Path $HOME 'Documents/data/hybrid-circuit-v2'),
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$Program = Join-Path $PSScriptRoot 'try_notebook.py'
$Readout = Join-Path $Data "v2bookplatefit$Family$Seed/live.f32"
if (-not ((Test-Path -LiteralPath $Python -PathType Leaf) -and
          (Test-Path -LiteralPath $Readout -PathType Leaf))) {
    throw 'The offline desk needs the local V2 environment and private BOOKPLATE files.'
}
$Launch = @('-I','-B',$Program,$Data,'--family',$Family,'--seed',$Seed)
if ($Check) { $Launch += '--ui-check' }
& $Python @Launch
if ($LASTEXITCODE -ne 0) { throw 'Desk stopped. Verify the V2 research environment.' }
