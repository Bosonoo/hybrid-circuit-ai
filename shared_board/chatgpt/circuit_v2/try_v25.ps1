# A manual offline simulator. No capture or real input. Run -Check to compare the first visit to the study.
[CmdletBinding()]
param(
    [string]$Inputs = (Join-Path $HOME 'Documents/data/hybrid-circuit-v2'),
    [string]$Python = (Join-Path $HOME '.venvs/hybrid-circuit-cpu/Scripts/python.exe'),
    [string]$TokenizerLibrary = (Join-Path $HOME '.venvs/hybrid-circuit-gpu/Lib/site-packages'),
    [ValidateRange(1,3)][int]$Seed = 1,
    [ValidateSet('Routes','Mixed','Forward','Coupled')][string]$Course='Routes',
    [switch]$Check,
    [switch]$Layout
)
$ErrorActionPreference='Stop'
$Course=switch($Course){'Routes'{'Routes'} 'Forward'{'Forward'} 'Coupled'{'Coupled'} 'Mixed'{'Mixed'}}
$ScriptPath=Join-Path $PSScriptRoot 'companion_room.py'
$Run=if($Course -eq 'Routes'){'v2pilothouse29'}else{'v2proscenium29'}
$Private=Join-Path $Inputs "$Run/$Seed"
if($Check -and $Layout){throw 'Choose one check at a time.'}
$Required=@($ScriptPath,$Python)
if(!$Layout){
    $Checks=if($Course -eq 'Routes'){@('optical.json','visit0_exam.json','visit0_repeat.json')}else{@('front.json','front0_exam.json','front0_repeat.json')}
    $Required+=@('desk.pt','sealed.json')+$Checks | ForEach-Object {Join-Path $Private $_}
    if($Course -ne 'Routes'){
        $Required+=@('desk.pt','sealed.json') | ForEach-Object {Join-Path $Inputs "v2pilothouse29/$Seed/$_"}
    }
    if($Course -eq 'Coupled'){
        $Required+=@('ready.json','screen_0.json','desk_0.json','restore_0.json','restore_11.json') | ForEach-Object {Join-Path $Inputs "v2intermission29/$Seed/$_"}
    }
    if($Course -in @('Forward','Coupled')){
        $Required+=@('verified.json','neutral_0.json','exam_0.json','repeat_0.json') | ForEach-Object {Join-Path $Inputs "v2gangway29/$Seed/$_"}
    }
}
foreach($File in $Required){
    if(!(Test-Path -LiteralPath $File -PathType Leaf)){throw 'A required local file is missing. No download will be attempted.'}
}
$Mode=if($Layout){'layout'}elseif($Check){'check'}else{'open'}
$SavedHome=$env:CIRCUIT_V2_HOME
try {
    $env:CIRCUIT_V2_HOME=$Inputs
    & $Python -I -B -c "import sys,runpy;sys.path.append(sys.argv.pop());sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')" $ScriptPath $Inputs $Mode $Seed $Course $TokenizerLibrary
    if($LASTEXITCODE){throw 'Local simulator failed. Check the Python environment and study files.'}
} finally {
    $env:CIRCUIT_V2_HOME=$SavedHome
}
