# RNNoiseネイティブライブラリー

RNNoise v0.1.1の入力ノイズ抑制ライブラリーを、Windows x64のC DLLとしてビルドしています。声質変換は別のAIエンジンが担当します。実行時にGCC、MSYS2、CUDA、追加のモデル取得は不要です。

## 出典と利用条件

- 公式リポジトリ: https://github.com/xiph/rnnoise
- 固定タグ: `v0.1.1`
- 取得した公式ZIP: https://codeload.github.com/xiph/rnnoise/zip/refs/tags/v0.1.1
- ZIPのSHA256: `0ecd574a7f466ca16761bdf6593518ff4fd24ea6e4b316c56af4c4b4080454b0`

`source/` に固定タグの元ソース一式を、元の著作権・利用条件を保持して収録しています。学習済みの既定ニューラル重みも同じタグの `source/src/rnn_data.c` に含まれます。別配布のモデルやv0.2のモデルは使用していません。配布条件は `COPYING` と各ソースファイル先頭の原文を参照してください。

このソースのCファイルとヘッダーは未改変です。公式Makefileの7ファイルを、Windows DLL向けのフラグで直接コンパイルしています。`HAVE_CONFIG_H` は定義していません。Windows向けビルド方法はプロジェクト独自の `scripts/build-rnnoise.ps1` にあります。

## 再ビルド

確認したコンパイラーはMSYS2 UCRT64のGCC 15.1.0 Rev5です。コンパイラーは配布exeに同梱しません。ソースのあるプロジェクトルートで次を実行します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-rnnoise.ps1
```

GCCを別の場所に用意した場合は `-Compiler C:/path/to/gcc.exe` を指定します。同じフォルダーの `objdump.exe` も必要です。スクリプトが使うPATHの変更はそのプロセス内だけで、OSの設定は変更しません。

出力は `native/rnnoise.dll` と `native/rnnoise.build.json` です。コンパイラー、ビルドフラグ、ソース、出力SHA256、依存DLLを記録します。x86-64基準のCPU命令と静的GCCランタイムを使い、出力DLLがWindowsシステムDLL以外を要求した場合はビルド検査を失敗させます。

確認済みDLLの輸入は `KERNEL32.dll` とWindows UCRT APIのみで、libgcc・winpthread・MSYSランタイムのDLLには依存していません。MinGW-w64とGCCのランタイムに関する通知・例外文は `toolchain/` に収録しています。

## C APIの基本検証

```powershell
.venv/Scripts/python.exe scripts/check-rnnoise.py
```

MSYS2のないPATHを使う独立したPythonプロセスで、`rnnoise_get_frame_size`、`rnnoise_get_size`、既定モデルの `rnnoise_create`、`rnnoise_process_frame`、`rnnoise_destroy` を確認します。1フレームは48kHzの480サンプル（10ms）。C APIのfloat音声は16bit PCM相当の振幅を使います。

生成した有声音とシード固定ノイズ80フレーム、初期無音8フレームで、有限な出力と音声確率、初期無音出力0、生成信号の非ゼロ出力、作成・破棄の完了を確認しています。原本は `artifacts/rnnoise-native-smoke.json` です。マイク録音は行わず、音声ファイルも保存しません。これはC APIと依存物の検証であり、ノイズ抑制の聴感や、アプリ全体の遅延を評価した結果ではありません。
