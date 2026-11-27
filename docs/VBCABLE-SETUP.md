# VB-CABLEを使ってDiscordとVALORANTへ変換声を送る

2026年11月19日の確認では、このPCのこえスイッチは通話用出力に **SteelSeries Sonar - Microphone** を選んでいました。SonarのMicチャンネルはマイクを読み取るアプリ向けです。こえスイッチが再生する変換声は、仮想ケーブルの再生側に送り、DiscordやVALORANTは反対側をマイクとして読み取ります。[SteelSeries公式の経路説明](https://support.steelseries.com/hc/en-us/articles/19318513397261-What-is-drag-drop-app-routing-and-how-does-it-work)、[VB-Audio公式の経路説明](https://vb-audio.com/Cable/)

```text
HyperX QuadCast 2 → こえスイッチ → CABLE Input → CABLE Output → Discord / VALORANT
```

このPCでは2026年11月20日にCABLE Input／Outputを検出し、WASAPIの48 kHzで確認音が再生側から録音側まで届くことを確認しました。こえスイッチ0.3.5の通話先をCABLE Input、通話へ送る音量を100%に設定し、Discordのマイクテストで本人が変換声を確認しました。Windowsの既定出力がCABLE Inputになった場合は、通話前に普段の再生先へ戻してください。VALORANTで初めて使うときは、ゲーム内のループバックテストで確認します。

## 準備済みファイル

このPCには、VB-Audio公式の **VBCABLE_Driver_Pack46** を取得・展開済みです。64bit Windows用インストーラーは次の場所にあります。

`D:\realtime-voice-changer\artifacts\prerequisites\VBCABLE_Driver_Pack46\VBCABLE_Setup_x64.exe`

このフォルダーのファイル一式を同じ場所に保ったまま使用します。VB-CABLEはVB-AudioのDonationwareです。個人利用ではまず試用でき、役立つ場合の寄付・ライセンス購入が案内されています。業務・組織利用の条件は別途確認してください。[公式配布ページ](https://vb-audio.com/Cable/)、[公式ライセンス説明](https://vb-audio.com/Services/licensing.htm)

## VB-CABLEの導入

WindowsにCABLE InputとCABLE Outputが表示されている場合は、[再起動後の選択](#再起動後の選択)へ進みます。

1. 作業を保存し、こえスイッチの変換を停止します。
2. 上記フォルダーの `readme.txt` にある利用許諾を確認します。
3. `VBCABLE_Setup_x64.exe` を右クリックし、**管理者として実行**を選びます。UACの許可は利用者自身で行います。確認済みの署名者は **BUREL VINCENT Entrepreneur individuel** です。
4. セットアップ画面の **Install Driver** を押し、完了の表示まで待ちます。
5. 作業を保存したうえでWindowsを再起動します。公式手順でもインストール後の再起動が必要とされています。[VB-Audio公式手順](https://vb-audio.com/Cable/)

## 再起動後の選択

こえスイッチを起動し、**機器を再検出**で一覧を更新します。

| 場所 | 選択するもの |
|---|---|
| こえスイッチの入力マイク | 使用中のHyperX QuadCast 2またはAG03MK2 |
| こえスイッチの通話用出力 | **CABLE Input (VB-Audio Virtual Cable)** のWindows WASAPI側 |
| こえスイッチの自分用ヘッドホン | 普段の物理ヘッドホン。CABLE Inputとは別に指定 |
| こえスイッチの通話へ送る音量 | まず **100%**。通話側の出力ピークとテストで音量を調整 |
| Discord・VALORANTの入力デバイス | **CABLE Output (VB-Audio Virtual Cable)** |
| Discord・VALORANTの出力デバイス | 普段の物理ヘッドホン |

CABLE **Inputは再生側**、CABLE **Outputは録音側**です。新しい機器がアプリの一覧に出ないときは、そのアプリを終了して起動し直します。

Windowsの既定出力がCABLE Inputに変わった場合は、通常のヘッドホンへ戻します。ゲーム音や相手の声をCABLE Inputへ送ると、マイク入力へ混ざります。

## 確認

1. **こえスイッチ**でBeatrice変換を開始します。話したときに入力メーターと「出力ピーク 通話」の両方が動くことを確認します。通話ピークが0%の場合は、通話へ送る音量と再生先を確認します。
2. **Windows**の「設定 → システム → サウンド → 入力」でCABLE Outputのプロパティを開き、「テストを開始」を押して話します。停止後に再生し、変換声を確認します。ここで聞こえれば、Windowsの録音側まで届いています。[Microsoft公式のマイクテスト](https://support.microsoft.com/ja-jp/windows/hardware/drivers/how-to-set-up-and-test-microphones-in-windows)
3. **Discord**の「ユーザー設定 → 音声・ビデオ」で入力をCABLE Outputにして、マイクテストで変換声を確認します。確認後はテストを停止します。実通話ではミュートと入力モードを確認し、プッシュトゥトーク（PTT）なら設定したキーを押しながら話します。[Discord公式のマイクテスト](https://support.discord.com/hc/ja/articles/360020641332)、[Discord公式の入力モード](https://support.discord.com/hc/ja/articles/211376518)
4. **VALORANT**の「設定 → オーディオ → ボイスチャット」で入力をCABLE Outputにして、ループバックテストで変換声を確認します。確認後はテストをオフにします。実際に使うパーティー・チームのボイスチャットを有効にします。PTTの初期キーはパーティーが **U**、チームが **V** です。ゲームで変更済みなら、設定画面のキーを使います。[Riot公式の確認手順](https://support.riotgames.com/ja-jp/valorant/gameplay/valorant-voice-chat-troubleshooting)
5. こえスイッチの自分用モニターをF8またはボタンで切り替えます。モニターをオフにしても、マイクテストの折り返しから変換声が聞こえれば、通話用出力は続いています。

## 取得・署名の検査記録

2026年11月16日、このPCでWindowsの `Get-AuthenticodeSignature` とSHA256を確認しました。確認対象は公式配布ページから直接取得したPack46です。INFのWindows x64ドライバーバージョンは **3.5.2.0（2026-10-31）** でした。

| ファイル | Windowsでの署名結果・署名者 |
|---|---|
| VBCABLE_Setup_x64.exe | Valid / BUREL VINCENT Entrepreneur individuel |
| vbaudio_cable64_win10.cat | Valid / Microsoft Windows Hardware Compatibility Publisher |
| vbaudio_cable64_win10.sys | Valid / BUREL VINCENT Entrepreneur individuel |

取得ファイルのSHA256です。

- 公式ZIP: `BC44E8974191A5A2427D6C979E2DAB08DBB09925F3F435DFA2F0BA3E45B6EB90`
- x64セットアップ: `734C35DFA6D98F48782A451633CEB471166EC70D60482FD89A1123D0EE3C4F41`
- x64カタログ: `5D24C17858B49AD83BB856C66C24C5C2AECDB89CBAAE2F8179C15D351124FA9F`

詳細は `artifacts/prerequisites/VBCABLE-signatures.json` に保存しています。導入後は、WindowsのCABLE Output、Discordのマイクテスト、VALORANTのループバックテストの順に確認してください。
