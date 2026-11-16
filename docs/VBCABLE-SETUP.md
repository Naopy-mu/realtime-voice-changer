# VB-CABLEを使ってDiscordへ変換声を送る

このPC用に、VB-Audio公式の **VBCABLE_Driver_Pack46** を取得・展開しました。インストーラーの起動、ドライバー導入、再起動、Discordの設定変更はまだ行っていません。

## 準備済みファイル

64bit Windows用インストーラー:

`D:\realtime-voice-changer\artifacts\prerequisites\VBCABLE_Driver_Pack46\VBCABLE_Setup_x64.exe`

このフォルダーのファイル一式を同じ場所に保ったまま使用します。VB-CABLEはVB-AudioのDonationwareです。個人利用ではまず試用でき、役立つ場合の寄付・ライセンス購入が案内されています。業務・組織利用の条件は別途確認してください。[公式配布ページ](https://vb-audio.com/Cable/)、[公式ライセンス説明](https://vb-audio.com/Services/licensing.htm)

## インストールに必要な操作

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
| こえスイッチの通話へ送る音量 | まず **100%**。0%ではDiscordへ音が届きません |
| Discordの入力デバイス | **CABLE Output (VB-Audio Virtual Cable)** |
| Discordの出力デバイス | 普段の物理ヘッドホン |

CABLE **Inputは再生側**、CABLE **Outputは録音側**です。変換した音をCABLE Inputへ送り、その反対側のCABLE OutputをDiscordがマイクとして読みます。[VB-Audioの経路説明](https://vb-audio.com/Cable/)

Discordでは左下の歯車から **ユーザー設定 → 音声・ビデオ** を開き、入力と出力を指定します。[Discord公式の設定案内](https://support.discord.com/hc/ja/articles/214925018)

Windowsの既定出力がCABLE Inputに変わった場合は、通常のヘッドホンへ戻します。ゲーム音や相手の声までCABLE Inputへ送る設定にすると、それらもDiscordの入力に混ざります。

## 確認

1. こえスイッチでBeatrice変換を開始し、入力メーターが動くことを確認します。
2. Discordのマイクテストで変換声が届くことを確認し、テスト再生を終了します。マイクテスト中の折り返し音はDiscord自身の再生です。[Discord公式のマイクテスト説明](https://support.discord.com/hc/en-us/articles/360020641332-Mic-Testing)
3. 相手側またはCABLE Outputを録音する別アプリで、モニターOFFの間も変換声が続くことを確認します。
4. F8またはモニターボタンでON/OFFを切り替え、自分用だけが止まること、数秒OFFの後も古い声がまとめて再生されないことを確認します。
5. 自分用モニター音量だけを変え、通話側の音量が変わらないことを確認します。

## 取得・署名の検査記録

2026年11月16日、このPCでWindowsの `Get-AuthenticodeSignature` とSHA256を確認しました。確認対象は公式配布ページから直接取得したPack46です。INFのWindows x64ドライバーバージョンは **3.5.2.0（2026-10-31）** でした。

| ファイル | Windowsでの署名結果・署名者 |
|---|---|
| VBCABLE_Setup_x64.exe | Valid / BUREL VINCENT Entrepreneur individuel |
| vbaudio_cable64_win10.cat | Valid / Microsoft Windows Hardware Compatibility Publisher |
| vbaudio_cable64_win10.sys | Valid / BUREL VINCENT Entrepreneur individuel |

SHA256:

- 公式ZIP: `BC44E8974191A5A2427D6C979E2DAB08DBB09925F3F435DFA2F0BA3E45B6EB90`
- x64セットアップ: `734C35DFA6D98F48782A451633CEB471166EC70D60482FD89A1123D0EE3C4F41`
- x64カタログ: `5D24C17858B49AD83BB856C66C24C5C2AECDB89CBAAE2F8179C15D351124FA9F`

詳細は `artifacts/prerequisites/VBCABLE-signatures.json` に保存しています。これらは取得したファイルに対する検査結果です。ドライバーのインストールとDiscordへの実送信は、上の操作を行った後に確認します。
