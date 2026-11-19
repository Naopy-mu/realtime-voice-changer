# 入力側の声に合わせる学習実験

木陰モノの声を学習する標準トレーナーとは別の、入力側に対する追加実験です。本人が同じITA文を普段の声で読んだ録音と、木陰モノの対応録音を使います。本人の録音を女声用フォルダーへ混ぜる方式ではありません。

公式トレーナーは、発音特徴を取り出すPhoneExtractorと音高推定器を固定しており、出力声質の生成器を学習します。このツールではPhoneExtractorの128次元の出力に対する、小さなアフィン補正を対の録音から学習します。補正は既存の最終1×1畳み込みへまとめて保存するため、推論時の層数や先読み幅を増やしません。個別の「男声成分」を周波数で切り取るフィルターではなく、改善が保証された公式手順でもありません。

## 録音とデータの分割

- `training/recorder/` の録音ツールから保存した48kHz・モノラルPCM16と `manifest.json` を使います。録音の保存と大学への転送は別操作です。この学習ツール自身には録音・転送機能がありません。
- 最初の32文は、学習用24文と最終確認用8文の小規模な動作試験です。品質を判断する十分な量とは扱いません。必要なら60文＋確認用10文へ増やします。
- 学習用24文のうち、決定的なハッシュ順で5文を調整用に分け、残る19文で係数を求めます。最終確認用8文は学習にも設定の選択にも使いません。木陰モノ側の対応音声も、その20文の保留セットから選んでいます。
- WAV・対応先・分割・公式モデルとソースをSHA256で照合します。受信したPCM16が上限の+32767または下限の-32768に達する録音、極端な小音量、信頼性の低い時間対応は除外し、使える組が足りなければ停止します。フルスケールに達していない高いピークだけでは除外しません。
- 時間対応は、固定モデルの特徴から一度だけ求めます。これは文字認識ではないため、読み間違いを完全に検出できません。本人の元WAVは変更せず、特徴抽出時だけ前後の長い無音部分を余裕を持って除きます。リアルタイムの語尾にゲートを追加しません。

## 実行

まずデータだけを検査します。標準ライブラリのみで動作し、GPU計算や出力作成は行いません。

```bash
python3 adaptation/source_head.py \
  --source-manifest /path/to/source-session/manifest.json \
  --target-manifest data/manifest.json \
  --upstream upstream \
  --output output/source-head-pilot \
  --check-only
```

単一GPUが使える専用環境で、チェック済みのデータを指定します。すでに完了した標準の女声モデル一式がある場合は `--base-bundle` を指定できます。指定先のPhoneExtractorが固定モデルと一致しない場合は、組合せを拒否します。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv-training/bin/python -I adaptation/source_head.py \
  --source-manifest /path/to/source-session/manifest.json \
  --target-manifest data/manifest.json \
  --upstream upstream \
  --output output/source-head-pilot \
  --allocation-confirmed \
  --base-bundle output/main/paraphernalia_train_00010000
```

大学での書出しとWindowsでの書出しでは、同じ固定モデルでもFP16への丸めで少数の値が異なる場合があります。今回の実際の書出しでは3,622,304個中8個のバックボーン係数が1ULPだけ異なり、最終層は完全一致でした。この場合だけ、信頼できる転送元の書出しマニフェストに記録された値を `--base-phone-sha256 <phone_extractor.binのSHA256>` で明示できます。現在のローカルファイルから値を拾って根拠にする用途ではありません。

明示したSHA256の完全一致に加え、最終層の完全一致、変化するバックボーン係数64個以下、差1ULP以下、絶対差0.0001以下、相対RMS差0.000001以下をすべて確認します。補正モデル一式を作る際は、確認済みの元モデルのバックボーン7,211,584バイトをそのまま保持し、最後の33,024バイトの最終層だけを差し替えます。`CREDIT.txt` などのクレジット・説明ファイルも保持します。

CPUで実行する場合だけ `--device cpu` を明示します。CUDAが使用できないときにCPUへ自動で切り替えることはしません。既存の出力先は上書きしません。
特徴抽出を再利用する場合は別の専用場所を `--cache-dir /path/to/source-feature-cache` で指定できます。入力音声・固定モデル・抽出手順からキーを作り、各キャッシュファイルのSHA256を照合します。

このPCのCPU・4スレッドで、公開音声3本を使った事前測定も行いました。初回準備後、3.4秒の特徴抽出は約0.045秒、17.48秒は約0.222秒、同じ17.48秒のWORLD音高計算は約1.82秒でした。この測定プロセスの最大ワーキングセットは約394MiBです。32文全体と本人の実録音での所要時間は別途測ります。女声の本学習は大学GPUで行っても、この追加実験は本人の録音をPC外へ出さずに実行できます。

## 出力と判定の限界

`adaptation-report.json` に組ごとの時間対応、除外理由、入力のSHA256、学習・調整・最終確認のID、係数と設定の選択経緯を記録します。`learned-correction.npz` は実際に求めた16,512個の係数です。音高の中央値・範囲と一定の半音補正の提案も記録しますが、アプリ設定へ自動適用しません。音高はフォルマントの測定値ではありません。

調整用の特徴誤差が基準より1%以上下がり、各文の悪化と補正の大きさの上限も満たす場合だけ、新しい `phone_extractor.bin` を出力します。条件を満たさなければ終了コード3で元の方式を維持します。`--base-bundle` を指定した場合は `experimental-paraphernalia/` に新しいモデル一式を作り、元のモデルは変更しません。

特徴誤差が下がっても、自然さ・発音の明瞭さ・サー音の改善を証明したことにはなりません。最終確認用の本人の声と、その後の普段の会話で、標準女声モデルと補正モデルを聞き比べます。子音、語尾、ざらつき、母音、抑揚を確認し、劣化する場合は採用しません。アプリへの自動登録や起動中の設定変更は行いません。

## 実装の確認

`training/tests/test_source_adaptation.py` は合成特徴を使い、時間対応の拒否、未知データへの学習結果、元の方式を残す判定、保留データの除外、係数の畳み込みへの統合、入力ハッシュを検証します。

`validate_export.py` は実際の固定済みPhoneExtractorを使い、統合前後の計算と公式のFP16書出し形式を確認します。ここでの乱数入力は音質評価ではありません。

```bash
python -I adaptation/validate_export.py --upstream upstream --report reports/source-head-export-parity.json
```

`verify_model_bundle.py` は、指定したSHA256のZIPを新しい場所へ安全に展開し、通常のBeatriceエンジンで公開テスト音声を変換します。`CREDIT.txt` を含む本学習のZIPにも対応します。すでに展開済みの場合は `--model-dir` を使います。計測はプラグイン内のCPU処理時間とプロセス間往復時間で、マイクからヘッドホンまでの遅延ではありません。マイク・再生機器・起動中のアプリ設定は使用しません。

```bash
python -I adaptation/verify_model_bundle.py \
  --archive models/main-01-export.zip --sha256 <転送元で記録したZIPのSHA256> \
  --expected-phone-sha256 <転送元のphone_extractor.binのSHA256> \
  --extract-dir models/main-01 \
  --public-wav upstream/assets/test/common_voice_ja_38833628_16k.wav \
  --report reports/main-01-model-validation.json
```

実際のスモークモデルを使った、合成係数の差し替え試験も `validate_portable_head_bundle.py` で行えます。これは書出し・読み込みの確認専用で、本人の声を学習したモデルではありません。出力フォルダーにも `SYNTHETIC-TEST-ONLY` と明記します。

根拠となる実装：Beatrice Trainer固定版 `f34836de014b86956096878aecb8d3b17feaaa0b` の `beatrice_trainer/__main__.py`（PhoneExtractor、ConverterNetwork、prepare_training、公式bin出力）。
同じ文を対応付けるテキストは、パブリックドメインの [ITAコーパス](https://github.com/mmorise/ita-corpus)です。
この追加学習手順は本プロジェクト独自の試験実装であり、公式トレーナー自体は変更していません。
