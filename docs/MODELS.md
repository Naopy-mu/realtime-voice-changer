# AIモデルと依存物

0.2.0ではBeatriceの公式VST3を別プロセスでホストする日本語向け経路を追加しました。従来のLLVCも残しています。どちらもニューラルネットワークによる声質変換で、ピッチ変更だけのエフェクトではありません。取得後の変換にクラウドAPI、CUDA、モデル学習は不要です。

## Beatrice 日本語向け（別途取得）

| 項目 | 内容 |
|---|---|
| 公式プラグイン | Beatrice 2.0.0-rc.3 Windows VST3 |
| 公式モデル | Beatrice 2.0.0-rc.0 公式モデル1 |
| 初期話者 | ID 1 つくよみちゃん（コーパス）。ID 0はUTAU、ID 2は刻鳴時雨、ID 3はOLUNE |
| ホスト | Pedalboard 0.9.26を使う独立した `KoeSwitch-VSTHost.exe`。通常のVST3 APIでロード |
| 音声形式 | 48kHz、モノラル。機器入出力も48kHz。CPU動作 |
| 配置 | `external/beatrice/`。プラグイン、TOML、5個のbinと元の規約をローカル保持 |
| 取得元・条件 | [Beatrice公式](https://prj-beatrice.com/)、[公式モデル1利用規約](https://prj-beatrice.com/2.0.0-rc.0-official-model-1-terms) |

公式推論ライブラリのプライベートAPIは呼び出しません。公式に配布されたVST3を、ユーザーが別途取得してホストします。公式プラグインとモデルは配布ZIPに含めず、`scripts/package.ps1` も `external/` を除外します。モデルのパラメーターファイルは再配布禁止です。声ごとの用途条件、必要ファイル、SHA256、手動設定は [BEATRICE.md](BEATRICE.md) にまとめています。

## LLVC 初期モデル（同梱）

| 項目 | 内容 |
|---|---|
| エンジン | [KoeAI/LLVC](https://github.com/KoeAI/LLVC) |
| 重みの公開元 | [KoeAI/llvc_models](https://huggingface.co/KoeAI/llvc_models) |
| 対象話者 | 女性話者8312。公式構成名は `f_8312_ls360` |
| 重み | `models/G_500000.pth`、約39.5MB |
| 構成 | `models/config.json`。LLVC公式 `experiments/llvc/config.json` 由来 |
| 重みのSHA256 | `CCEB7AB9621F84D62D283725AE3281CACB04F762D6A088FE3E97C1A29D4B8C0E` |
| 利用条件 | コードはMIT、モデル配布元のモデルカードはMIT表示。著作権・許諾文を `licenses/LLVC-MIT.txt` に収録 |
| 音声形式 | モデル内部16kHz、モノラル。機器入出力48kHzから連続FIRフィルターで変換 |
| 最小処理単位 | 208サンプル、13ms。画面から13/26/52msを選択 |

必要なモデルファイルは上の2つだけです。HuBERT、RMVPE、RVCのモデル、学習用データ一式は不要です。モデルはexeから分離して `models` フォルダーに置きます。取得後はネットワークなしで推論できます。

取得に失敗した場合は、次のリンクから保存し、画面の「モデルフォルダー」で2ファイルのある場所を指定します。

- [学習済み重みの直接取得先](https://huggingface.co/KoeAI/llvc_models/resolve/main/models/checkpoints/llvc/G_500000.pth)
- [公式構成ファイル](https://raw.githubusercontent.com/KoeAI/LLVC/main/experiments/llvc/config.json)
- [モデルカードの原文](https://huggingface.co/KoeAI/llvc_models/raw/main/README.md)
- [LLVCの論文](https://arxiv.org/abs/2311.00873)

PowerShellから `scripts/download-model.ps1` を実行すると、既定ではリポジトリの `models` へ取得し、上記SHA256を検査します。

## 自然さの評価範囲

このモデルは英語音声で学習されています。日本語、声量、マイク、話し方への適合は実際の発話で確認してください。16kHzモデルなので高域の表現にも上限があります。声質の変換を実装した試作ですが、任意の入力で「自然な日本語女声になる」との保証や主観評価済みとの主張はしていません。

日本語の自然さと聞き取りやすさを優先する場合は、Beatrice経路と比較してください。Beatriceも任意の入力で自然さを保証するものではなく、マイクや話し方に合わせた実声評価が必要です。

## 0.3.0のノイズ抑制モデル

Beatriceの変換後に、公開済みの **DeepFilterNet3_ll** を使います。女声への変換モデルとは別の、48kHz音声用のノイズ抑制モデルです。学習や音声の外部送信は行いません。

- 配布元: [DeepFilterNet公式モデル](https://github.com/Rikorose/DeepFilterNet/tree/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models)。原本は `DeepFilterNet3_ll_onnx.tar.gz`、SHA256は `5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a`。
- 配置先: `models/enhancement/DeepFilterNet3_ll/`。`enc.onnx`、`erb_dec.onnx`、`df_dec.onnx`、`state.json`、`MODEL.json` を一組で保持します。配布ZIPに同梱します。
- 利用条件: 著者の公式READMEでコード・重みとも **MITまたはApache-2.0**。通知文と変更内容を `licenses/deepfilter` に収録します。
- 変更: 学習済み重みを保持し、GRUと畳み込みの過去状態を次のフレームへ渡すONNX入出力を追加しています。元モデルとの連続推論の一致を検証します。

「サー音の抑制」を「切」にすると、この段を通しません。配置・再取得・追加遅延・聴き比べの説明は [NOISE-SUPPRESSION.md](NOISE-SUPPRESSION.md) を参照してください。

## 同梱するランタイム

GUIにはPython 3.11、PyTorch CPU版、ONNX Runtime CPU版、NumPy、SciPy、sounddevice/PortAudio、Tk/TclをPyInstallerのフォルダー形式で同梱します。VSTホストは別フォルダーの専用ランタイムにNumPyとPedalboardを同梱します。2つの `_internal` は統合しません。利用者がPythonを別途インストールする必要はありません。

GUI・IPCクライアントはMIT、自作ホストの `src/beatrice_vst.py`、`src/vst_host.py` とホスト用ビルドスクリプトはGPL-3.0-onlyです。PedalboardはGPLv3です。ライセンス全文、Pedalboard v0.9.26と固定サブモジュールのソース、自作ホストのソースを `licenses/vst-host-source` に収録します。上流C++ソースの再コンパイルは今回の検証範囲に含みません。依存物のバージョンとライセンス文は `licenses/third-party/DEPENDENCIES.json` と同フォルダー、LLVCの変更点は `licenses/LLVC-SOURCE.md` を参照してください。

VB-CABLEは外部の仮想オーディオドライバーです。この配布物には含めません。必要な場合は[VB-Audio公式サイト](https://vb-audio.com/Cable/)のDonationware条件に従って別途導入してください。

