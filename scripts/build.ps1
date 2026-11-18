param([switch]$SkipTests, [string]$OutputRoot = 'dist')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Run scripts\bootstrap.ps1 first.' }
# PyInstaller --noconfirm may replace the existing application directory.
# Validate the absolute target and reject junctions before permitting that action.
$workspaceAbsolute = [IO.Path]::GetFullPath($taskRoot).TrimEnd('\')
$candidate = if ([IO.Path]::IsPathRooted($OutputRoot)) { $OutputRoot } else { Join-Path $taskRoot $OutputRoot }
$outputAbsolute = [IO.Path]::GetFullPath($candidate).TrimEnd('\')
$releaseDir = Join-Path $outputAbsolute 'KoeSwitch'
if (-not $releaseDir.StartsWith($workspaceAbsolute + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Build output must stay inside the workspace.'
}
$checkPath = $releaseDir
while ($checkPath.Length -ge $workspaceAbsolute.Length) {
    if (Test-Path -LiteralPath $checkPath) {
        $entry = Get-Item -LiteralPath $checkPath -Force
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw ('Build output may not pass through a junction or symbolic link: ' + $checkPath)
        }
    }
    if ($checkPath.Equals($workspaceAbsolute, [StringComparison]::OrdinalIgnoreCase)) { break }
    $checkPath = Split-Path -Parent $checkPath
}
$env:PYTHONUTF8 = '1'
$sourceDir = Join-Path $taskRoot 'src'
$versionFile = Join-Path $taskRoot 'scripts\windows-version-info.txt'
$hookDir = Join-Path $taskRoot 'scripts\hooks'
$mainEntry = Join-Path $sourceDir 'main.py'
$hostEntry = Join-Path $sourceDir 'vst_host.py'
$mainBuild = Join-Path $taskRoot 'build'
Push-Location -LiteralPath $taskRoot
try {
    $enhancementModels = Join-Path $taskRoot 'models\enhancement'
    $enhancementManifest = Join-Path $enhancementModels 'DeepFilterNet3_ll\MODEL.json'
    if (-not (Test-Path -LiteralPath $enhancementManifest)) {
        & $pythonPath (Join-Path $taskRoot 'scripts\prepare-deepfilter.py')
        if ($LASTEXITCODE -ne 0) { throw 'Noise suppression model preparation failed.' }
    }
    if (-not $SkipTests) {
        & $pythonPath -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { throw 'Verification tests failed.' }
    }
    & $pythonPath -m PyInstaller --noconfirm --onedir --windowed --name KoeSwitch --version-file $versionFile --paths $sourceDir --additional-hooks-dir $hookDir --hidden-import llvc.model --hidden-import llvc.cached_convnet --exclude-module onnx --exclude-module pedalboard --exclude-module pedalboard_native --exclude-module beatrice_vst --exclude-module vst_host --distpath $outputAbsolute --workpath $mainBuild $mainEntry
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
    # The GPL VST host is a separate process with a separate Python runtime.
    # Never merge its _internal directory with the GUI's _internal directory.
    $hostOutput = Join-Path $releaseDir 'engines'
    $hostBuild = Join-Path $taskRoot 'build\vst-host'
    New-Item -ItemType Directory -Force -Path $hostBuild | Out-Null
    & $pythonPath -m PyInstaller --noconfirm --onedir --console --name KoeSwitch-VSTHost --version-file $versionFile --paths $sourceDir --hidden-import pedalboard_native --collect-all pedalboard --exclude-module torch --exclude-module scipy --exclude-module sounddevice --exclude-module tkinter --distpath $hostOutput --workpath $hostBuild --specpath $hostBuild $hostEntry
    if ($LASTEXITCODE -ne 0) { throw 'VST host PyInstaller build failed.' }
    $releaseModels = Join-Path $releaseDir 'models'
    New-Item -ItemType Directory -Force -Path $releaseModels | Out-Null
    foreach ($filename in @('G_500000.pth', 'config.json')) {
        $source = Join-Path $taskRoot ('models\' + $filename)
        if (-not (Test-Path -LiteralPath $source)) { throw ('Missing model file: ' + $source) }
        Copy-Item -LiteralPath $source -Destination (Join-Path $releaseModels $filename) -Force
    }
    Copy-Item -LiteralPath $enhancementModels -Destination $releaseModels -Recurse -Force
    foreach ($folder in @('docs', 'licenses')) {
        Copy-Item -LiteralPath (Join-Path $taskRoot $folder) -Destination $releaseDir -Recurse -Force
    }
    foreach ($filename in @('README.md', 'LICENSE', 'VERSION')) {
        Copy-Item -LiteralPath (Join-Path $taskRoot $filename) -Destination $releaseDir -Force
    }
    & $pythonPath scripts/collect-licenses.py (Join-Path $releaseDir 'licenses\third-party')
    if ($LASTEXITCODE -ne 0) { throw 'License collection failed.' }
    $hostSource = Join-Path $releaseDir 'licenses\vst-host-source\koeswitch-host'
    New-Item -ItemType Directory -Force -Path (Join-Path $hostSource 'src'), (Join-Path $hostSource 'scripts') | Out-Null
    foreach ($filename in @('beatrice_vst.py', 'vst_host.py')) {
        Copy-Item -LiteralPath (Join-Path $taskRoot ('src\' + $filename)) -Destination (Join-Path $hostSource ('src\' + $filename)) -Force
    }
    Copy-Item -LiteralPath (Join-Path $taskRoot 'scripts\build-vst-host.ps1') -Destination (Join-Path $hostSource 'scripts\build-vst-host.ps1') -Force
    Copy-Item -LiteralPath (Join-Path $taskRoot 'scripts\windows-version-info.txt') -Destination (Join-Path $hostSource 'scripts\windows-version-info.txt') -Force
    Copy-Item -LiteralPath (Join-Path $taskRoot 'licenses\COPYING-VST-HOST-GPL3.txt') -Destination (Join-Path $hostSource 'COPYING') -Force
    Copy-Item -LiteralPath (Join-Path $taskRoot 'requirements-lock.txt') -Destination (Join-Path $hostSource 'requirements-lock.txt') -Force
    Write-Host ('Executable: ' + (Join-Path $releaseDir 'KoeSwitch.exe'))
    Write-Host ('VST host: ' + (Join-Path $hostOutput 'KoeSwitch-VSTHost\KoeSwitch-VSTHost.exe'))
} finally {
    Pop-Location
}

