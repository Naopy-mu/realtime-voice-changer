param(
    [Parameter(Mandatory=$true)][string]$SessionDir,
    [string]$HostName = 'gpu04.ced.cei.uec.ac.jp',
    [string]$UserName = 's2411607',
    [int]$Port = 22
)
$ErrorActionPreference = 'Stop'
$taskTrainingRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $taskTrainingRoot '.venv-verify/Scripts/python.exe'
$taskHelper = Join-Path $PSScriptRoot 'ssh_session_helper.py'
$taskKnownHosts = Join-Path $env:USERPROFILE '.ssh/known_hosts'
$Host.UI.RawUI.WindowTitle = 'こえスイッチ：大学GPUへのSSH接続'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONNOUSERSITE = '1'
Write-Host '大学GPUサーバーへの接続用ウィンドウです。'
Write-Host ('接続先: ' + $UserName + '@' + $HostName)
Write-Host '大学アカウントのパスワードは、このウィンドウへ直接入力してください。'
Write-Host '入力文字は表示されません。チャットやファイルへパスワードを保存しません。'
Write-Host '接続後はサーバーの読み取り確認を行います。Ctrl+Cで接続を閉じられます。'
Write-Host ''
& $taskPython -X utf8 $taskHelper --session-dir $SessionDir --host $HostName --user $UserName --port $Port --known-hosts $taskKnownHosts
$taskHelperExit = $LASTEXITCODE
Write-Host ''
Write-Host ('接続用プログラムは終了しました。終了コード: ' + $taskHelperExit)
Read-Host 'Enterキーで閉じる'
exit $taskHelperExit
