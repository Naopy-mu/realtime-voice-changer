param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
$trainingRoot = Split-Path -Parent $PSScriptRoot
$taskRoot = Split-Path -Parent $trainingRoot
$pythonPath = Join-Path $taskRoot '.venv\Scripts\python.exe'
$recorderRoot = Join-Path $trainingRoot 'recorder'
$outputRoot = [IO.Path]::GetFullPath((Join-Path $recorderRoot 'dist\0.1.6'))
$workspaceAbsolute = [IO.Path]::GetFullPath($taskRoot).TrimEnd('\')
$candidate = Join-Path $outputRoot 'KoeSwitch-SourceRecorder'
while ($candidate.Length -ge $workspaceAbsolute.Length) {
    if (-not $outputRoot.StartsWith($workspaceAbsolute + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Recorder build must stay inside this workspace.'
    }
    if (Test-Path -LiteralPath $candidate) {
        if ((Get-Item -LiteralPath $candidate -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Recorder output may not pass through a junction or symlink.'
        }
    }
    if ($candidate.Equals($workspaceAbsolute, [StringComparison]::OrdinalIgnoreCase)) { break }
    $candidate = Split-Path -Parent $candidate
}
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $taskRoot
try {
    if (-not $SkipTests) {
        & $pythonPath -m unittest discover -s training/tests -p test_source_recorder.py -v
        if ($LASTEXITCODE -ne 0) { throw 'Recorder verification failed.' }
        & $pythonPath -m unittest discover -s training/tests -p test_recorder_ruby_data.py -v
        if ($LASTEXITCODE -ne 0) { throw 'Reading annotation verification failed.' }
        & $pythonPath -m unittest discover -s training/tests -p test_ruby_view.py -v
        if ($LASTEXITCODE -ne 0) { throw 'Reading display verification failed.' }
        & $pythonPath -m unittest discover -s training/tests -p test_recording_batches.py -v
        if ($LASTEXITCODE -ne 0) { throw 'Recording batch verification failed.' }
        & $pythonPath -m unittest discover -s training/tests -p test_recorder_sessions_ui.py -v
        if ($LASTEXITCODE -ne 0) { throw 'Recorder startup/resume verification failed.' }
    }
    $promptData = (Join-Path $recorderRoot 'prompts.json') + ';recorder'
    $provenanceData = (Join-Path $recorderRoot 'ita-text-source.json') + ';recorder'
    $noticeData = (Join-Path $recorderRoot 'ita-text') + ';recorder/ita-text'
    & $pythonPath -m PyInstaller --noconfirm --onedir --windowed --name KoeSwitch-SourceRecorder --paths $recorderRoot --add-data $promptData --add-data $provenanceData --add-data $noticeData --exclude-module torch --exclude-module torchaudio --exclude-module onnxruntime --exclude-module pedalboard --distpath $outputRoot --workpath training/recorder/build --specpath training/recorder/build (Join-Path $recorderRoot 'recorder.py')
    if ($LASTEXITCODE -ne 0) { throw 'Recorder executable build failed.' }
    $release = Join-Path $outputRoot 'KoeSwitch-SourceRecorder'
    foreach ($name in @('README.md', 'ita-text-source.json')) {
        Copy-Item -LiteralPath (Join-Path $recorderRoot $name) -Destination $release -Force
    }
    Write-Host ('Recorder executable: ' + (Join-Path $release 'KoeSwitch-SourceRecorder.exe'))
} finally {
    Pop-Location
}
