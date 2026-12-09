# 16｜実装・動作・測定妥当性の証拠台帳

調査：2026-12-04、Windows、作業ツリー。コード位置は調査時点。`.git` がないのでコミット番号での照合は行えない。本文の式・図は[04](04_measurement_formulas.md)、主要技術の概要は[01](01_project_architecture.md)。

```text
ソースの機能 → その機能のテスト → 実機の動作 → 人体の参照測定との一致 → 仮説の検証
  このうち、後ろの段階は前の段階から論理的に保証できない。
```

|根拠の対象|コードの場所・関数|確認した証拠／残っていること|
|---|---|---|
|静止動画N/A/P|`app.py:96 measure_page` → `src/analysis_pipeline.py:97 run_static_analysis` → `src/posture_analysis.py:190 analyze_postures`|`tests/test_static_app.py:52 test_create_measure_and_reload`：1本／3本、模擬点で保存と再表示。人での角度誤差は求めていない|
|タイムスタンプ異常|`src/video_processor.py:93 _scan_timestamps`, `:118 process_video`|`tests/test_video_processor.py:73 test_missing_timestamps_use_one_nominal_time_basis_and_keep_quality_error`, `:89 test_mixed_bad_timestamps_are_rejected_before_inference`, `:106 test_reference_video_rejects_known_vfr_or_nominal_duration_mismatch`。スマートフォン各機種のコーデック動作を保証しない|
|静止画と立位基準|`src/reference_images.py:76 decode_photo`, `:104 ImagePoseEstimator`／`src/reference_pipeline.py:77 prepare_baseline`|`tests/test_reference_tab.py:81 test_register_compare_reload_and_switch_baseline`：登録・基準の切替・再表示。以前の公式Lite公開画像デモは実測被験者データではない|
|正規化・符号・手動マーカー|`src/reference_analysis.py:76 marker_angle`, `:91 analyze_sample`, `:197 compare_sample`|`tests/test_reference_analysis.py:24 test_matching_image_zero_and_replace_baseline`, `:41 test_sign_and_distance_invariance`, `:49 test_statistics_and_missing_markers`。架空点で計算の性質を確認、服・撮影・マーカーの誤差は別|
|側面／背面の2D|`src/running_heart_rate_video.py:28 _rear_sample`, `:49 analyze_running_video`／`form_analyzer.py:102 FormAnalyzer.analyze`|`tests/test_running_heart_rate_video.py:107 test_rear_is_unsigned_pixel_plane_and_requires_both_usable_hips`、`tests/test_pipeline.py:122 test_side_video_headless`。実走での精度なし|
|デスクトップUSBライブ|`main.py:85 run`, `session_logger.py:179 SessionLogger.log`|`tests/test_pipeline.py:84 test_capture_failure_saves_and_releases_resources` などはテスト入力。実カメラの同期精度は未立証|
|BLE復号・再接続|`src/heart_rate_ble.py:44 parse_heart_rate_measurement`, `:214 _connect`, `:236 _connection`|`tests/test_heart_rate_ble.py:35 test_parse_heart_rate_measurement`, `:226 test_repeated_connect_disconnect_uses_same_loop_and_cleans_up`, `:286 test_link_loss_retries_then_stops_at_retry_limit`。模擬バックエンド。ユーザー報告はWindowsでペアリング済み、接続試行エラーあり。実機BPMの成功証拠なし|
|記録の所有権・欠損|`src/heart_rate_session.py:90-148 HeartRateSessionService` の開始・停止・保存|`tests/test_heart_rate_app.py:41 test_worker_queue_recording_gaps_and_immutable_session`, `:190 test_mock_live_ui_reruns_do_not_duplicate_recording`。画面再実行で二重記録しない経路をテスト|
|動画との最近傍同期・集計|`src/heart_rate_sync.py:147 synchronize`, `:227 summarize`／`src/heart_rate_running.py:55 _save`|`tests/test_heart_rate_sync.py:81 test_offset_nearest_tolerance_and_deterministic_ties_without_mutation`, `:110 test_known_gaps_block_frames_samples_and_cross_gap_nearest`, `:143 test_statistics_use_recording_end_and_occupied_bins_not_matched_frames`。物理時計の精度を示すものではない|
|PCカメラ同期の時刻|`session_logger.py:179 log`／`src/heart_rate_capture.py:20 read_capture`|`tests/test_heart_rate_app.py:95 test_desktop_capture_anchor_and_owner`。PC取得完了が基準、露光時刻と同一とは限らない|
|CSV・描画・研究試行|`src/data_export.py:46 json_bytes`, `:77 csv_bytes`／`src/heart_rate_store.py:198 save_recording`, `:250 save_sync`／`src/heart_rate_running.py:27 synced_figure`|`tests/test_heart_rate_app.py:135 test_ui_csv_sync_and_reload`。元心拍と同期フレームを分離。`tests/test_heart_rate_store.py:203 test_symlinks_are_not_followed` はWindowsの権限不足でスキップ|

## 再試験と保存先

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip list
.\.venv\Scripts\python.exe -m pytest -q -rs
```

2026-12-04の全体テスト：**167件通過、93サブテスト通過、1件スキップ**（シンボリックリンク作成権限、WinError 1314）。テストには分析用の合成ランドマーク、合成動画、模擬BLE、Streamlit AppTestが含まれる。以前の公式Liteデモで「公開素材から作った12フレームが処理された」という確認は、実走行の「正解率100%」ではない。

- 静止動画は `data/output/session-…/run-…/` の `posture_summary.csv`, `posture_frames.csv`, `landmarks.csv`, `session_metadata.json`（`src/data_export.py:177 save_analysis`）。
- 立位基準・比較は `src/reference_store.py:36 _baseline_parent`, `:114 save_baseline`, `:178 save_comparison`。代表値や設定をJSON、比較をCSV、元の静止画はローカル保存される。動画は永続保存しない。
- 心拍は `data/output/session-…/heart-rate/recording-…/heart_rate_raw.csv` と、同期フォルダーの `synchronized_metrics.csv`, `session_summary.csv`, `synchronization.json` 等（`src/heart_rate_store.py:198-222,250-301`）。例：1件の心拍を数フレームに割り当てても、原観測の計数は1のまま。
- デスクトップは `output/participants/…` の別スキーマ（`session_logger.py:95-148 start`）。Streamlit CSVの空欄とデスクトップの `NaN` はいずれも0に置換しない。出力に写真や心拍が含まれる場合、許可なしに共有しない。

現時点で発表できるのは、**計算式・実装とテストで確認した動作**。参加者数・試行別の実測値・測定精度・効果は、検証結果がない限りこの文書から補わない。
