# Windowsでの再ビルド

現在のバージョンは0.2.1です。バージョン表示は `VERSION` と `scripts/windows-version-info.txt` に記録しています。

64bit Windows 10/11とインターネット接続を用意します。ビルド環境はこのフォルダー配下に作成します。システムのPythonやNVIDIA CUDAは不要です。

1. ソース一式を、書き込み可能なフォルダーへ展開します。
2. そのフォルダーでPowerShellを開き、以下を実行します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download-model.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1
```

`bootstrap.ps1` はuv 0.9.11とCPython 3.11.14を `.tools` へ取得し、`.venv` へ `requirements-lock.txt` の固定バージョンを導入します。`requirements.txt` は直接依存物の一覧、lockファイルは間接依存物も含む確認時の構成です。PyTorchは公式のCPU専用Windows wheelを直接指定しています。モデルのSHA256は取得時に検査します。ソースにはモデル構成ファイルと必要なLLVC実装を含めています。

`build.ps1` は単体検証を実行後、PyInstaller 6.16.0で `dist/KoeSwitch/KoeSwitch.exe` と依存ファイルを作成します。次に、GPLのVSTホストを `dist/KoeSwitch/engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe` へ別の専用ランタイムとともに作成します。2つの `_internal` を混ぜないでください。別ファイルのLLVCモデル、説明書、ライセンス、VSTホストの対応ソースもコピーします。`dist/KoeSwitch` フォルダー全体が配布単位です。exeだけ移動しても動作しません。

既に検証が終わっている場合は `scripts/build.ps1 -SkipTests` で検証を省略できます。ビルドには数分と数GBの空き領域が必要です。配布ZIPとソースZIPは次で作成できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1
```

`artifacts/KoeSwitch-win-x64.zip` はexe・LLVCモデル・依存物・GPLホストの対応ソースを含み、`artifacts/KoeSwitch-source.zip` はソース・検証コード・再ビルド手順・モデル構成・上流GPL依存物のソースを含みます。ソースZIPのLLVCモデル重みは取得スクリプトで別途入手します。Beatriceのプラグイン・モデルを置く `external`、実録音、個人設定、ログ、Pythonの開発環境はZIPに含めません。

旧版exeを開いたまま別のフォルダーへ作成する場合:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -OutputRoot dist/clear
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1 -ReleasePath dist/clear/KoeSwitch
```

この場合のexeは `dist/clear/KoeSwitch/KoeSwitch.exe` です。旧版を閉じ、同じPCの `dist/natural/KoeSwitch/settings.json` と `external` フォルダーを新しい `dist/clear/KoeSwitch` へコピーすると、既存設定と取得済みモデルを引き継げます。画面のVST3・TOML指定を確認してから開始してください。モデルを再取得する必要はありません。配布ZIPでは引き継いだ `external` と個人設定を引き続き除外します。

生成したexeで機器を選択・保存した後、`KoeSwitch.exe --gui-live-test --report <絶対パスのjson>` を実行すると、GUIと同じ非同期開始・停止経路を実機で2回検証できます。検証中は両出力の最終音量を0にし、試験用の音量を設定ファイルへ保存しません。

開発時のGUI起動:

```powershell
.venv/Scripts/python.exe src/main.py
```

単体検証のみ:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

音声機器や実測結果は実行環境に依存します。同梱サンプルによる推論確認と、実際のマイク・仮想ケーブル・Discordを使う確認を分けて行ってください。PyInstallerで生成するexeはコード署名していません。

