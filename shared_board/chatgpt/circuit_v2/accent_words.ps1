# Private ACCENT fixture. No speaker device and no microphone.
$ErrorActionPreference = 'Stop'
if (-not [Console]::IsOutputRedirected) { throw 'Run using accent_sound.py' }
Add-Type -AssemblyName System.Speech
$words = 'Ada Ben Cal Dan Eve Fay Gus Hal Ivy bell drum horn lamp torch candle pen chalk pencil sound light mark wait has need'.Split(' ')
$reader = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $reader.SetOutputToNull()
    $voices = @($reader.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' -and $_.VoiceInfo.Name -like 'Microsoft * Desktop*'
    } | Sort-Object { $_.VoiceInfo.Name })
    if ($voices.Count -lt 2) { throw 'Two offline voices required' }
    for ($v = 0; $v -lt 2; $v++) {
        $reader.SelectVoice($voices[$v].VoiceInfo.Name)
        $reader.Rate = 0
        for ($j = 0; $j -lt $words.Count; $j++) {
            $audio = New-Object System.IO.MemoryStream
            try {
                $reader.SetOutputToWaveStream($audio)
                $reader.Speak($words[$j])
                $reader.SetOutputToNull()
                $code = [Convert]::ToBase64String($audio.ToArray())
                [Console]::Out.WriteLine(("{0} {1} {2} {3}" -f $v,$j,$words[$j],$code))
            } finally {
                $reader.SetOutputToNull()
                $audio.Dispose()
            }
        }
    }
} finally {
    $reader.Dispose()
}
