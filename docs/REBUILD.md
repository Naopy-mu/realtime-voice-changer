# Windowsでの再ビルド

現在のバージョンは0.3.3です。バージョン表示は `VERSION` と `scripts/windows-version-info.txt` に記録しています。0.3.3は、選択したBeatriceモデルのTOMLから声の名前・話者IDを読み取り、1話者モデルのID 0を選択する更新です。

配布済みのexeを使う利用者には、Pythonもコンパイラーも不要です。以下はソースから再ビルドする開発者向けの手順です。

64bit Windows 10/11とインターネット接続を用意します。Pythonのビルド環境はこのフォルダー配下に作成するため、システムのPythonやNVIDIA CUDAは不要です。採用したDeepFilterNet3_llはONNX Runtimeで実行するため、GCC等によるDLLのコンパイルも不要です。

1. ソース一式を、書き込み可能なフォルダーへ展開します。
2. そのフォルダーでPowerShellを開き、以下を実行します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download-model.ps1
.\.venv\Scripts\python.exe scripts/prepare-deepfilter.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -OutputRoot dist/0.3.3
```

`bootstrap.ps1` はuv 0.9.11とCPython 3.11.14を `.tools` へ取得し、`.venv` へ `requirements-lock.txt` の固定バージョンを導入します。`requirements.txt` は直接依存物の一覧、lockファイルは間接依存物も含む確認時の構成です。PyTorchは公式のCPU専用Windows wheelを直接指定しています。DeepFilterNetの実行にはCPU版 `onnxruntime==1.23.2`、モデル準備には `onnx==1.19.1` を使います。ソースにはモデル構成ファイルと必要なLLVC実装を含めています。

`prepare-deepfilter.py` は固定URLから公式 `DeepFilterNet3_ll_onnx.tar.gz` を取得し、SHA256を検査します。原本のSHA256は `5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a` です。3つのONNXグラフについてGRUと畳み込みの状態入出力を公開し、元の連続系列推論とのパリティを検証して、`models/enhancement/DeepFilterNet3_ll` へ配置します。既存の学習済み重みは変更せず、学習も行いません。出典・ライセンス・変更内容は `licenses/deepfilter` に収録します。

`build.ps1` は単体検証を実行後、PyInstaller 6.16.0で `dist/0.3.3/KoeSwitch/KoeSwitch.exe` と依存ファイルを作成します。次に、GPLのVSTホストを `dist/0.3.3/KoeSwitch/engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe` へ別の専用ランタイムとともに作成します。2つの `_internal` を混ぜないでください。別ファイルのLLVC・DeepFilterNetモデル、説明書、ライセンス、VSTホストの対応ソースもコピーします。`dist/0.3.3/KoeSwitch` フォルダー全体が配布単位です。exeだけ移動しても動作しません。

既に検証が終わっている場合は `scripts/build.ps1 -SkipTests` で検証を省略できます。ビルドには数分と数GBの空き領域が必要です。配布ZIPとソースZIPは次で作成できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1 -ReleasePath dist/0.3.3/KoeSwitch -ArtifactTag 0.3.3
```

`artifacts/KoeSwitch-0.3.3-win-x64.zip` はexe・LLVCモデル・DeepFilterNet3_llモデル約36MB・依存物・ライセンス・GPLホストの対応ソースを含みます。`artifacts/KoeSwitch-0.3.3-source.zip` はソース・検証コード・再ビルド手順・モデル構成・取得と状態変換のスクリプト・上流GPL依存物のソースを含みます。ソースZIPからのビルドでは、LLVC重みとDeepFilterNet原本を上記のスクリプトで取得します。Beatriceのプラグイン・モデルを置く `external`、個人の学習素材・録音・学習済みモデル、個人設定、ログ、Pythonの開発環境はZIPに含めません。GPL依存物の対応ソースには、その上流が公開したテスト音声が含まれます。

RNNoiseとNSNet2は比較用の実験だけに使用し、アプリの実行経路には採用していません。旧RNNoise用のDLLビルド手順を実行する必要はありません。DeepFilterNetも0.3.1では手動比較用の試験機能で、初期値は「切」です。0.3.0の本人試聴で機械感が増したと報告されたため、合成ノイズの数値改善だけで自然さが改善したとは扱っていません。

ビルド先の例は次のとおりです。旧版が別フォルダーで動作中でも、その旧版のファイルは置き換えません。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -OutputRoot dist/0.3.3
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1 -ReleasePath dist/0.3.3/KoeSwitch -ArtifactTag 0.3.3
```

この場合のexeは `dist/0.3.3/KoeSwitch/KoeSwitch.exe` です。引き継ぐ際は旧版を閉じ、同じPCの `dist/0.3.2/KoeSwitch/settings.json` と `external` フォルダーを新しい `dist/0.3.3/KoeSwitch` へコピーします。0.2.1からも同様に移行できます。声・ピッチ・VQ・機器などは保存値を保持し、`clarity_mode` がない場合は「切」を使います。明示的に保存した「標準」「強」は維持するため、0.3.0の設定を引き継いだ場合は、停止中に「サー音の抑制（試験）」を「切」へ変更してから比較してください。画面のVST3・TOML指定を確認してから開始してください。モデルを再取得する必要はありません。配布ZIPでは引き継いだ `external` と個人設定を引き続き除外します。

`-OutputRoot` を省略したときのビルド先は `dist/KoeSwitch`、`-ReleasePath` を省略したときの配布元も同じです。版数付きフォルダーを使うときは両方を指定してください。`-ArtifactTag 0.3.3` を指定すると版数付きZIP名を使い、以前の安定版ZIPを保持できます。タグを省略すると従来の `KoeSwitch-win-x64.zip` と `KoeSwitch-source.zip` を作成します。

生成したexeで機器を選択・保存した後、`KoeSwitch.exe --gui-live-test --report <絶対パスのjson>` を実行すると、GUIと同じ非同期開始・停止経路を実機で2回検証できます。`--with-voice-diagnostic` も付けると、初回にアプリ内診断のカウントダウンから完了までを検証します。検証中は両出力の最終音量を0にし、試験用の音量を設定ファイルへ保存しません。人による読み上げ・聞こえ方の評価は別途必要です。

開発時のGUI起動:

```powershell
.venv/Scripts/python.exe src/main.py
```

単体検証のみ:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

音声機器や実測結果は実行環境に依存します。同梱サンプルによる推論確認と、実際のマイク・仮想ケーブル・Discordを使う確認を分けて行ってください。PyInstallerで生成するexeはコード署名していません。

