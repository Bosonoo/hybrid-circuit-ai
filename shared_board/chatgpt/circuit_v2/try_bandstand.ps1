# A manual offline simulator. No capture or real input. Run -Check to compare the first three turns to the study.
[CmdletBinding()]
param(
    [string]$Inputs = (Join-Path $HOME 'Documents/data/hybrid-circuit-v2'),
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-cpu/Scripts/python.exe'),
    [string]$TokenizerLibrary = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Lib/site-packages'),
    [ValidateRange(1,3)][int]$Seed = 1,
    [switch]$Check,
    [switch]$Layout
)
$ErrorActionPreference='Stop'
$ScriptPath=Join-Path $PSScriptRoot 'bandstand_room.py'
$Private=Join-Path $Inputs "v2bandstand28/$Seed"
if($Check -and $Layout){throw 'Choose one check at a time.'}
$Required=@($ScriptPath,$Python)
if(!$Layout){
    $Required+=@('desk.pt','sealed.json','check.json','pagedirect0_exam0.json','pagedirect0_repeat0.json')|ForEach-Object {Join-Path $Private $_}
}
foreach($File in $Required){
    if(!(Test-Path -LiteralPath $File -PathType Leaf)){throw 'A required local file is missing. No download will be attempted.'}
}
$Mode=if($Layout){'layout'}elseif($Check){'check'}else{'open'}
$SavedHome=$env:CIRCUIT_V2_HOME
try {
    $env:CIRCUIT_V2_HOME=$Inputs
    & $Python -I -B -c "import sys,runpy;sys.path.append(sys.argv.pop());sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')" $ScriptPath $Inputs $Mode $Seed $TokenizerLibrary
    if($LASTEXITCODE){throw 'Local simulator failed. Check the Python environment and study files.'}
} finally {
    $env:CIRCUIT_V2_HOME=$SavedHome
}
