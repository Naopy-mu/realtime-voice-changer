param(
    [string]$Compiler = 'D:\Programs\MSYS2\ucrt64\bin\gcc.exe',
    [string]$SourcePath = '',
    [string]$OutputPath = 'native/rnnoise.dll'
)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
if (-not $SourcePath) { $SourcePath = Join-Path $taskRoot 'licenses\rnnoise\source' }
$SourcePath = (Resolve-Path -LiteralPath $SourcePath).Path
$Compiler = (Resolve-Path -LiteralPath $Compiler).Path
$compilerDir = Split-Path -Parent $Compiler
$objdump = Join-Path $compilerDir 'objdump.exe'
if (-not (Test-Path -LiteralPath $objdump)) { throw 'objdump.exe must be next to the selected GCC.' }
$candidate = if ([IO.Path]::IsPathRooted($OutputPath)) { $OutputPath } else { Join-Path $taskRoot $OutputPath }
$output = [IO.Path]::GetFullPath($candidate)
$workspace = [IO.Path]::GetFullPath($taskRoot).TrimEnd('\')
if (-not $output.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'DLL output must stay within the workspace.' }
if ([IO.Path]::GetExtension($output) -ne '.dll') { throw 'OutputPath must name a DLL.' }
$checkPath = $output
while ($checkPath.Length -ge $workspace.Length) {
    if (Test-Path -LiteralPath $checkPath) {
        if ((Get-Item -LiteralPath $checkPath -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Output may not pass through a junction or symbolic link.' }
    }
    if ($checkPath.Equals($workspace, [StringComparison]::OrdinalIgnoreCase)) { break }
    $checkPath = Split-Path -Parent $checkPath
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $output) | Out-Null
$sourceNames = @('denoise.c','rnn.c','rnn_data.c','rnn_reader.c','pitch.c','kiss_fft.c','celt_lpc.c')
$sources = foreach ($name in $sourceNames) {
    $path = Join-Path $SourcePath ('src\' + $name)
    if (-not (Test-Path -LiteralPath $path)) { throw ('Missing fixed RNNoise source: ' + $path) }
    $path
}
$flags = @('-shared','-O3','-std=gnu99','-march=x86-64','-mtune=generic','-static-libgcc',
           '-DRNNOISE_BUILD','-DDLL_EXPORT','-DWIN32','-Wl,--no-undefined',
           '-I' + (Join-Path $SourcePath 'include'), '-I' + (Join-Path $SourcePath 'src'))
$previousPath = $env:PATH
try {
    # Process-local PATH supplies cc1/as/ld dependencies; never edits system PATH.
    $env:PATH = $compilerDir + ';' + $previousPath
    $compilerVersion = (& $Compiler --version | Select-Object -First 1)
    $target = & $Compiler -dumpmachine
    if ($target -ne 'x86_64-w64-mingw32') { throw ('Expected a Windows x64 GCC; got ' + $target) }
    & $Compiler @flags @sources -o $output '-lm'
    if ($LASTEXITCODE -ne 0) { throw 'RNNoise DLL compilation failed.' }
    $details = & $objdump -p $output
    if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect the built DLL.' }
    $imports = @($details | Select-String 'DLL Name:\s*(\S+)' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    if ($imports.Count -eq 0) { throw 'No DLL import table was found.' }
    $unexpected = @($imports | Where-Object { $_ -notmatch '^(KERNEL32|ntdll|ADVAPI32|api-ms-win-crt-.+|ucrtbase|msvcrt)\.dll$' })
    if ($unexpected.Count -gt 0) { throw ('Unexpected external runtime DLL imports: ' + ($unexpected -join ', ')) }
    $report = [ordered]@{
        library = 'RNNoise'; version = '0.1.1'; source_tag = 'v0.1.1';
        source_url = 'https://codeload.github.com/xiph/rnnoise/zip/refs/tags/v0.1.1';
        source_archive_sha256 = '0ecd574a7f466ca16761bdf6593518ff4fd24ea6e4b316c56af4c4b4080454b0';
        compiler = $Compiler; compiler_version = $compilerVersion; target = $target;
        flags = $flags; source_files = $sourceNames; output = $output;
        output_sha256 = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash;
        output_bytes = (Get-Item -LiteralPath $output).Length;
        dll_imports = $imports; only_windows_system_imports = $true;
        default_trained_model = 'src/rnn_data.c from the same v0.1.1 tag';
        runtime_loading_test = 'Run scripts/check-rnnoise.py separately; not implied by import inspection.'
    }
    $report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath ([IO.Path]::ChangeExtension($output, '.build.json')) -Encoding UTF8
    Write-Output ('Built: ' + $output)
    Write-Output ('Windows system imports: ' + ($imports -join ', '))
} finally {
    $env:PATH = $previousPath
}
