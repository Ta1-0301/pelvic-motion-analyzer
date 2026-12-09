# 07｜Pixel Watch 3・心拍・Bluetooth

PPG（光電容積脈波）はLEDを照射し、皮膚から戻る光の強さの周期的変動を受光して拍動を推定する。光の変化→脈波→BPMは時計内部。電気信号を直接読むECGとは違う。走行中の腕の揺れ、装着ずれ、発汗、末梢血流、動作周期との取り違えなどの影響があり得る。時計の内部フィルタ・遅延・BLE通知周期は本コードからは分からない。

BPMは心拍の頻度。例えば架空の拍間隔0.8秒なら瞬間的な換算 `60/0.8=75 BPM`。HRVは拍間隔の変動で、平均75 BPMを知ってもHRVは分からない。RR欄をデコードできることと、時計が実際に値を送ること、臨床・研究品質でHRV解析できることは別。アプリにHRV分析はない。

```text
時計（Peripheral） → BLE広告 [180D] → PCでスキャン → GATT接続 → 2A37通知
                                                        ↓
                             Streamlit ← 記録サービス ← Queue ← asyncio BLE worker
```

|用語|意味・コード|
|---|---|
|BLE|省電力無線。ペアリングは認証情報、GATT接続と通知購読は別段階。Edgeは表示だけ|
|GATT|サービス（まとまり）とキャラクタリスティック（データ項目）で通信。HRS `0x180D` と Heart Rate Measurement `0x2A37` を使用 `src/heart_rate_ble.py:12-19,192-212 _scan,238-278 _connection`|
|Notification|クライアントが購読後、送信側から更新が届く。動画と同じ頻度や固定1Hzは保証されない|
|Bleakとasyncio|WinRTバックエンドとI/O待ちを扱うイベントループ。Pythonスレッド1本にループ、コールバックで受信、Queueで安全に手渡す `src/heart_rate_ble.py:99-177`|
|Streamlitとサービス|1秒ごとのUI再描画は受信頻度ではない。プロセス共有サービスと別の排出スレッドがUI非表示でも動く `src/heart_rate_monitor.py:52-123 _live_panel`、`src/heart_rate_session.py:220-239,308 get_service`|

### バイナリを読む例

`src/heart_rate_ble.py:44-76 parse_heart_rate_measurement`。最初のflagsの bit0が0なら8-bit、1なら16-bitリトルエンディアン。例 `00 96` → 150 BPM、`01 2C 01` → `0x012C=300`（デコード用の架空パケットで、生理学的な値の例ではない）。フラグがあれば接触状態、エネルギー消費欄、RRを読み、RRの単位は1/1024秒。任意フィールドは実際に届いた場合のみ。壊れたパケットを受けてもコールバックは破棄する（`:251-266 notification`）。受信にPCのUTCと単調ナノ秒を付与。時計内の測定時刻は取得しない。

### 実機・CSV・モックを分ける

- BLE実装には検索、機器選択、ペア要求の選択、GATT購読、意図しない切断から1・2・4秒で最大3回の試行、意図的切断の取消がある。初回の接続設定エラーの再試行と、リンク喪失後の再接続は別（`src/heart_rate_ble.py:163-190,214-236`）。5秒無受信を停止表示、明示録画中の停止／途絶をギャップ化（`src/heart_rate_session.py:15,167-218,241-295`）。
- CSVはユーザーが対応列を選ぶ。日時にUTCオフセットまたは相対時刻＋開始時刻。モックの再取込を拒否（`src/heart_rate_sync.py:68-117 import_samples`）。モックは `src/heart_rate_session.py:24-30 MockHeartRateSource` の決定的なデータで、研究統計から除く。
- **実機BPM受信は未立証**。模擬アダプターの試験成功と、ユーザーの `Pair/connect: TimeoutError`／`WinError -2147024874` の報告は両立する。「Windowsとペアリング済み」は購読成功ではない。`Pair/connect` は `pair=True` の経路の総称で、失敗段階を特定しない（`src/heart_rate_ble.py:214-225 _connect`）。時計の「心拍数の共有」に「接続」ボタンがあればその画面の表示に従い、既にWindows登録済みならアプリの追加ペア要求なしをまず試す。検索→接続→**生BPMが連続する**→停止／切断→再接続・欠損を、運動なしの短い予備試験で確認。結果は成功／失敗を記録し、未達時はCSVまたはデモに切り替える。

出典：Bluetooth SIG (2011) [Heart Rate Service 1.0](https://www.bluetooth.com/specifications/specs/heart-rate-service-1-0/)；Bleak contributors（継続更新）[Client API](https://bleak.readthedocs.io/en/latest/api/client.html)；Google（継続更新）[Pixel Watch ヘルプ](https://support.google.com/googlepixelwatch/)；Allen (2007) [PPGレビュー](https://doi.org/10.1088/0967-3334/28/3/R01)。
