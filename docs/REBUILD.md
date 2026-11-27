# Windowsでの再ビルド

現在のバージョンは0.3.6です。バージョン表示は `VERSION` と `scripts/windows-version-info.txt` に記録しています。

配布済みのexeを使う利用者には、Pythonもコンパイラーも不要です。以下はソースから再ビルドする開発者向けの手順です。

64bit Windows 10/11とインターネット接続を用意します。Pythonのビルド環境は、このフォルダー配下に作成します。変換とノイズ抑制はCPUで動作し、DeepFilterNet3_llはCPU版ONNX Runtimeで実行します。

1. ソース一式を、書き込み可能なフォルダーへ展開します。
2. そのフォルダーでPowerShellを開き、以下を実行します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download-model.ps1
.\.venv\Scripts\python.exe scripts/prepare-deepfilter.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -OutputRoot dist/0.3.6
```

`bootstrap.ps1` はuv 0.9.11とCPython 3.11.14を `.tools` へ取得し、`.venv` へ `requirements-lock.txt` の固定バージョンを導入します。`requirements.txt` は直接依存物の一覧、lockファイルは間接依存物も含む確認時の構成です。PyTorchは公式のCPU専用Windows wheelを直接指定しています。DeepFilterNetの実行にはCPU版 `onnxruntime==1.23.2`、モデル準備には `onnx==1.19.1` を使います。ソースにはモデル構成ファイルと必要なLLVC実装を含めています。

`prepare-deepfilter.py` は固定URLから公式 `DeepFilterNet3_ll_onnx.tar.gz` を取得し、SHA256を検査します。原本のSHA256は `5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a` です。3つのONNXグラフについてGRUと畳み込みの状態入出力を公開し、元の連続系列推論とのパリティを検証して、`models/enhancement/DeepFilterNet3_ll` へ配置します。既存の学習済み重みは変更せず、学習も行いません。出典・ライセンス・変更内容は `licenses/deepfilter` に収録します。

`build.ps1` は単体検証を実行後、PyInstaller 6.16.0で `dist/0.3.6/KoeSwitch/KoeSwitch.exe` と依存ファイルを作成します。次に、GPLのVSTホストを `dist/0.3.6/KoeSwitch/engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe` へ別の専用ランタイムとともに作成します。2つの `_internal` をそれぞれ元の位置に保ってください。別ファイルのLLVC・DeepFilterNetモデル、説明書、ライセンス、VSTホストの対応ソースもコピーします。`dist/0.3.6/KoeSwitch` フォルダー全体が配布単位です。

既に検証が終わっている場合は `scripts/build.ps1 -SkipTests` で検証を省略できます。ビルドには数分と数GBの空き領域が必要です。配布ZIPとソースZIPは次で作成できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1 -ReleasePath dist/0.3.6/KoeSwitch -ArtifactTag 0.3.6
```

`artifacts/KoeSwitch-0.3.6-win-x64.zip` はexe・LLVCモデル・DeepFilterNet3_llモデル約36MB・依存物・ライセンス・GPLホストの対応ソースを含みます。`artifacts/KoeSwitch-0.3.6-source.zip` はソース・検証コード・再ビルド手順・モデル構成・取得と状態変換のスクリプト・上流GPL依存物のソースを含みます。ソースZIPからのビルドでは、LLVC重みとDeepFilterNet原本を上記のスクリプトで取得します。Beatriceのプラグイン・モデルを置く `external`、個人の学習素材・録音・学習済みモデル、個人設定、ログ、Pythonの開発環境はZIPに含めません。GPL依存物の対応ソースには、その上流が公開したテスト音声が含まれます。

0.3.5のキー音抑制とサー音抑制は、同じDeepFilterNet3_llモデルを使います。変換後の高音の調整も個別に有効にできます。それぞれ初期値はオフです。[ノイズ抑制の詳細](NOISE-SUPPRESSION.md)

ビルド先の例は次のとおりです。旧版が別フォルダーで動作中でも、その旧版のファイルは置き換えません。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -OutputRoot dist/0.3.6
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package.ps1 -ReleasePath dist/0.3.6/KoeSwitch -ArtifactTag 0.3.6
```

この場合のexeは `dist/0.3.6/KoeSwitch/KoeSwitch.exe` です。設定を引き継ぐ際は旧版を閉じ、同じPCの `dist/0.3.5/KoeSwitch/settings.json` と、取得済みBeatriceが入った `external` フォルダーを新しい `dist/0.3.6/KoeSwitch` へコピーします。ほかの旧版からも同様に移行できます。旧版の設定に「抑揚の幅」がない場合は、標準の100%を使用します。画面のVST3・TOML指定を確認してから開始してください。

`-OutputRoot` を省略したときのビルド先は `dist/KoeSwitch`、`-ReleasePath` を省略したときの配布元も同じです。版数付きフォルダーを使うときは両方を指定してください。`-ArtifactTag 0.3.6` を指定すると版数付きZIP名を使い、以前の安定版ZIPを保持できます。タグを省略すると従来の `KoeSwitch-win-x64.zip` と `KoeSwitch-source.zip` を作成します。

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

