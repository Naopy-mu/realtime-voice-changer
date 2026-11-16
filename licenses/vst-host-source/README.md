# VSTホストのライセンスと対応ソース

`engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe` は独立した音声ホストです。自作の `beatrice_vst.py` と `vst_host.py` をGPL-3.0-onlyとして提供します。Pedalboard 0.9.26はSpotify ABのGPLv3ソフトウェアです。ライセンス全文は上の階層の `COPYING-VST-HOST-GPL3.txt`、上流の著作権・依存物表記は `Pedalboard-NOTICE.txt` を参照してください。

このフォルダーには、未改変のPedalboard v0.9.26の公式ソースと、そのタグが参照する5つのサブモジュールの固定コミットのソースアーカイブを収録しています。取得元、配置先、SHA256は `SOURCES.json` にあります。Pedalboard本体のアーカイブにはFFTW等の同梱ソースも含まれます。単にGitHubのタグだけを展開すると、JUCE等のサブモジュールが空になるため、すべて収録しています。

配布バイナリでは、PyPI公開のPedalboard 0.9.26 Windows CPython 3.11 wheelを未改変で使用し、PyInstallerでホストを作成しています。このPCでPedalboardのC++ソース自体を再コンパイルした検証は行っていません。ソース再コンパイルにはVisual StudioのC++ビルドツール、Windows SDK、CMake等、上流の構成が必要です。

## 上流ソースの復元

Python 3.11.14以上で次を実行します。新しい出力先を指定し、既存のソースは上書きしません。

```powershell
python reconstruct.py reconstructed
```

SHA256検査後に `reconstructed/pedalboard-0.9.26` へ本体とサブモジュールを展開します。ビルド設定、依存物、CI手順は展開先の `pyproject.toml`、`CMakeLists.txt`、`.github/workflows/all.yml`、`setup.py` に含まれます。[上流の固定タグ](https://github.com/spotify/pedalboard/tree/v0.9.26)

## 自作ホストのソースと再ビルド

exe配布物には `koeswitch-host/src/` の2ファイルと `koeswitch-host/scripts/build-vst-host.ps1` を収録します。プロジェクトのソースZIPでは、同じファイルをルートの `src/` と `scripts/` に収録しています。ホスト単体の再ビルドにはPython 3.11、NumPy 2.2.6、Pedalboard 0.9.26、PyInstaller 6.16.0を使用します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-vst-host.ps1 -PythonPath C:/path/to/python.exe
```

配布物を再配布するときは、GPLの通知と対応ソースへのアクセスを維持してください。このフォルダーと自作ホストのソースを含める構成を用意しています。Beatriceのプラグイン・モデルはこのGPL提供物に含まず、ユーザーが公式から別途取得します。
