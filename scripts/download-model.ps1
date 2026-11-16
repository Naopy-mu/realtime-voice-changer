param([string]$Destination = '')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
if (-not $Destination) { $Destination = Join-Path $taskRoot 'models' }
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
$modelPath = Join-Path $Destination 'G_500000.pth'
$expected = 'CCEB7AB9621F84D62D283725AE3281CACB04F762D6A088FE3E97C1A29D4B8C0E'
if ((Test-Path -LiteralPath $modelPath) -and (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash -eq $expected) {
    Write-Host 'Existing model hash verified.'
} else {
    $downloadPath = Join-Path $Destination 'G_500000.pth.download'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://huggingface.co/KoeAI/llvc_models/resolve/main/models/checkpoints/llvc/G_500000.pth' -OutFile $downloadPath
    if ((Get-FileHash -LiteralPath $downloadPath -Algorithm SHA256).Hash -ne $expected) {
        throw 'Model SHA256 mismatch. The downloaded file was not activated.'
    }
    Move-Item -LiteralPath $downloadPath -Destination $modelPath -Force
}
$sourceConfig = Join-Path $taskRoot 'models\config.json'
$targetConfig = Join-Path $Destination 'config.json'
if ([IO.Path]::GetFullPath($sourceConfig) -ne [IO.Path]::GetFullPath($targetConfig)) {
    Copy-Item -LiteralPath $sourceConfig -Destination $targetConfig -Force
}
Write-Host ('Model is ready: ' + $modelPath)

