param([string]$ReleasePath = 'dist/KoeSwitch', [string]$ArtifactTag = '')
$ErrorActionPreference = 'Stop'
if ($ArtifactTag -and $ArtifactTag -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$') {
    throw 'ArtifactTag must contain only letters, digits, periods, underscores or hyphens.'
}
$artifactPrefix = if ($ArtifactTag) { 'KoeSwitch-' + $ArtifactTag } else { 'KoeSwitch' }
$taskRoot = Split-Path -Parent $PSScriptRoot
$artifactsDir = Join-Path $taskRoot 'artifacts'
$workspaceAbsolute = [IO.Path]::GetFullPath($taskRoot).TrimEnd('\')
$candidate = if ([IO.Path]::IsPathRooted($ReleasePath)) { $ReleasePath } else { Join-Path $taskRoot $ReleasePath }
$releaseDir = [IO.Path]::GetFullPath($candidate).TrimEnd('\')
if (-not $releaseDir.StartsWith($workspaceAbsolute + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Release directory must stay inside the workspace.'
}
$checkPath = $releaseDir
while ($checkPath.Length -ge $workspaceAbsolute.Length) {
    if (Test-Path -LiteralPath $checkPath) {
        $entry = Get-Item -LiteralPath $checkPath -Force
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw ('Release directory may not pass through a junction or symbolic link: ' + $checkPath)
        }
    }
    if ($checkPath.Equals($workspaceAbsolute, [StringComparison]::OrdinalIgnoreCase)) { break }
    $checkPath = Split-Path -Parent $checkPath
}
if (-not (Test-Path -LiteralPath (Join-Path $releaseDir 'KoeSwitch.exe'))) {
    throw ('Build KoeSwitch.exe in this directory first: ' + $releaseDir)
}
New-Item -ItemType Directory -Force -Path $artifactsDir | Out-Null
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Write-Zip {
    param([string]$ZipPath, [string]$BasePath, [object[]]$Files, [string]$Prefix = '')
    $baseAbsolute = [IO.Path]::GetFullPath($BasePath).TrimEnd('\') + '\'
    $zipStream = [IO.File]::Open($ZipPath, [IO.FileMode]::Create, [IO.FileAccess]::Write)
    $archive = [IO.Compression.ZipArchive]::new($zipStream, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($item in $Files) {
            $absolute = [IO.Path]::GetFullPath($item.FullName)
            if (-not $absolute.StartsWith($baseAbsolute, [StringComparison]::OrdinalIgnoreCase)) {
                throw ('Archive entry is outside intended directory: ' + $absolute)
            }
            $relative = $absolute.Substring($baseAbsolute.Length).Replace('\', '/')
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $absolute, $Prefix + $relative, [IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    } finally {
        $archive.Dispose()
        $zipStream.Dispose()
    }
}

# Runtime-generated reports, recordings, settings, and logs never enter the release.
$releaseFiles = @(Get-ChildItem -LiteralPath $releaseDir -File -Recurse | Where-Object {
    $relative = $_.FullName.Substring($releaseDir.Length).TrimStart('\')
    $relative -notmatch '^(artifacts|logs|external|training|recordings)(\\|/)' -and
    $relative -notmatch '^settings\.json(\.tmp)?$' -and
    $_.Extension -ne '.log' -and $_.Extension -ne '.wav'
})
$runtimeZip = Join-Path $artifactsDir ($artifactPrefix + '-win-x64.zip')
Write-Zip -ZipPath $runtimeZip -BasePath $releaseDir -Files $releaseFiles -Prefix 'KoeSwitch/'

# Explicit source allowlist: no Python environment, model weights, research, or recordings.
$sourceFiles = @()
foreach ($folder in @('src', 'tests', 'scripts', 'experiments')) {
    $directory = Join-Path $taskRoot $folder
    if (Test-Path -LiteralPath $directory) {
        $sourceFiles += Get-ChildItem -LiteralPath $directory -File -Recurse | Where-Object { $_.Extension -in @('.py', '.ps1', '.txt') }
    }
}
foreach ($folder in @('docs', 'licenses')) {
    $sourceFiles += Get-ChildItem -LiteralPath (Join-Path $taskRoot $folder) -File -Recurse
}
foreach ($filename in @('README.md', 'LICENSE', 'VERSION', '.gitignore', 'requirements.txt', 'requirements-lock.txt', 'models\config.json')) {
    $sourceFiles += Get-Item -LiteralPath (Join-Path $taskRoot $filename)
}
$sourceZip = Join-Path $artifactsDir ($artifactPrefix + '-source.zip')
Write-Zip -ZipPath $sourceZip -BasePath $taskRoot -Files $sourceFiles -Prefix 'KoeSwitch-source/'
Get-Item -LiteralPath $runtimeZip, $sourceZip | Select-Object FullName, Length
