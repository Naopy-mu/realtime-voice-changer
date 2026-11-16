param()
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$toolsDir = Join-Path $taskRoot '.tools'
$uvPath = Join-Path $toolsDir 'uv\uv.exe'
$env:UV_CACHE_DIR = Join-Path $toolsDir 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsDir 'python'
New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
if (-not (Test-Path -LiteralPath $uvPath)) {
    $uvZip = Join-Path $toolsDir 'uv.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.9.11/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvZip
    Expand-Archive -LiteralPath $uvZip -DestinationPath (Join-Path $toolsDir 'uv') -Force
}
& $uvPath python install 3.11.14 --no-bin --no-registry
if ($LASTEXITCODE -ne 0) { throw 'Python download failed.' }
$pythonPath = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.11.14-windows-x86_64-none\python.exe'
$venvDir = Join-Path $taskRoot '.venv'
if (-not (Test-Path -LiteralPath (Join-Path $venvDir 'Scripts\python.exe'))) {
    & $uvPath venv --python $pythonPath $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
& $uvPath pip install --python (Join-Path $venvDir 'Scripts\python.exe') -r (Join-Path $taskRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host 'Build environment is ready.'

