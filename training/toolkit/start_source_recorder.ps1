param([string]$Settings)
$ErrorActionPreference = 'Stop'
$trainingRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $trainingRoot
$recordingsRoot = Join-Path $trainingRoot 'recordings'
$recorderExe = Join-Path $trainingRoot 'recorder\dist\0.1.8\KoeSwitch-SourceRecorder\KoeSwitch-SourceRecorder.exe'
$arguments = @('--recordings-root', ('"' + $recordingsRoot + '"'))
if ($Settings) {
    $settingsPath = (Resolve-Path -LiteralPath $Settings).Path
    $arguments += @('--settings', ('"' + $settingsPath + '"'))
}
if (Test-Path -LiteralPath $recorderExe) {
    # This is an interactive recorder the user must see and control.
    Start-Process -FilePath $recorderExe -ArgumentList $arguments -WorkingDirectory $workspaceRoot -WindowStyle Normal
} else {
    $pythonPath = Join-Path $workspaceRoot '.venv\Scripts\pythonw.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Recorder executable or workspace Python environment was not found.' }
    $entryPath = Join-Path $trainingRoot 'recorder\recorder.py'
    Start-Process -FilePath $pythonPath -ArgumentList (@('-X', 'utf8', ('"' + $entryPath + '"')) + $arguments) -WorkingDirectory $workspaceRoot -WindowStyle Normal
}
