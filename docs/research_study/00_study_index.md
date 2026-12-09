# Pelvic Motion Analyzer：研究発表のための学習ノート

調査基準日：2026-12-04。発表：2026-12-23。Python の基本は知っているが、画像認識・運動学・統計は初めて、という読者向け。アプリ本体の変更を伴わない。`ファイル:行（関数）` は調査時点の実装。数値例はすべて架空、論文数値は出典を明記し、本研究の参加者・走行結果とは区別する。

## 発表の核

**姿勢の指示を変えたときに、映像上の姿勢指標と同じ速度での心拍応答がどう変わるかを調べるための試作システム。** 腰と足の相対位置、肩–腰線の傾き、左右 HIP 線の傾きは、それぞれ別の2D代理指標。HIP は ASIS/PSIS ではない。BPM は酸素消費量でもランニングエコノミーでもない。コードが動くこと・時計が通信すること・人体の量を正確に測れること・条件差を統計的に示すことは別々に立証する。

```text
撮影 → 検出（推定点） → 計算（2D代理指標） → 時刻結合（観測BPM） → 試行の代表値 → 被験者内比較
         ↓誤検出              ↓投影誤差             ↓時計差          ↓欠測             ↓小標本
```

例：画像上の差 `100 × (0.15−0.10) = +5` は「基準より腰–足部の相対位置が正方向へ5脚長百分率単位」、5 cm・骨盤5°・心拍5 BPMのどれでもない（`src/reference_analysis.py:197-212 compare_sample`）。

|順|教材|読んだあとできること|
|---|---|---|
|1|[01 アーキテクチャ](01_project_architecture.md)・[16 証拠台帳](16_implementation_evidence.md)|どの画面がどの関数を通り、何を保存するか指さす|
|2|[02 MediaPipe](02_mediapipe_fundamentals.md)・[03 骨盤](03_pelvic_biomechanics.md)・[04 数式](04_measurement_formulas.md)|角度・相対位置・解剖学の違いを絵と計算で説明|
|3|[05 走行](05_running_gait_analysis.md)・[06 動画と信号](06_video_signal_processing.md)|動画上で測れる範囲とフィルタの影響を説明|
|4|[07 時計とBLE](07_pixel_watch_ble.md)・[08 時刻同期](08_time_synchronization.md)|受信、コード実装、実機確認の境界を説明|
|5|[09 エコノミー](09_running_economy.md)・[10 研究計画](10_experimental_design.md)・[11 統計](11_statistics.md)|実験単位と検証できる仮説を定義|
|6|[12 文献](12_prior_research.md)・[13 限界](13_limitations.md)|先行研究の数値を誤引用せず、優先対策を出す|
|7|[14 発表Q&A](14_presentation_qa.md)・[15 理解度テスト](15_understanding_tests.md)・[17 学習計画](17_priority_learning_plan.md)|30秒で口頭説明、45問＋コード10問で確認|
