# SPDX-License-Identifier: GPL-3.0-only
param([string]$PythonPath = '', [string]$OutputRoot = 'dist-vst-host')
$ErrorActionPreference = 'Stop'
$sourceRoot = Split-Path -Parent $PSScriptRoot
if (-not $PythonPath) { $PythonPath = Join-Path $sourceRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw 'Pass a Python 3.11 environment with numpy, pedalboard==0.9.26 and pyinstaller installed using -PythonPath.' }
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path
$workspace = [IO.Path]::GetFullPath($sourceRoot).TrimEnd('\')
$candidate = if ([IO.Path]::IsPathRooted($OutputRoot)) { $OutputRoot } else { Join-Path $sourceRoot $OutputRoot }
$absoluteOutput = [IO.Path]::GetFullPath($candidate).TrimEnd('\')
$target = Join-Path $absoluteOutput 'KoeSwitch-VSTHost'
if (-not $target.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Output must stay within the host source directory.' }
$checkPath = $target
while ($checkPath.Length -ge $workspace.Length) {
    if (Test-Path -LiteralPath $checkPath) {
        if ((Get-Item -LiteralPath $checkPath -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Output may not pass through a junction or symbolic link.' }
    }
    if ($checkPath.Equals($workspace, [StringComparison]::OrdinalIgnoreCase)) { break }
    $checkPath = Split-Path -Parent $checkPath
}
$buildDir = Join-Path $sourceRoot 'build\vst-host'
$sourceDir = Join-Path $sourceRoot 'src'
$versionFile = Join-Path $sourceRoot 'scripts\windows-version-info.txt'
$hostEntry = Join-Path $sourceDir 'vst_host.py'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
Push-Location -LiteralPath $sourceRoot
try {
    & $PythonPath -m PyInstaller --noconfirm --onedir --console --name KoeSwitch-VSTHost --version-file $versionFile --paths $sourceDir --hidden-import pedalboard_native --collect-all pedalboard --exclude-module torch --exclude-module scipy --exclude-module sounddevice --exclude-module tkinter --distpath $absoluteOutput --workpath $buildDir --specpath $buildDir $hostEntry
    if ($LASTEXITCODE -ne 0) { throw 'VST host build failed.' }
} finally {
    Pop-Location
}
