# 01｜プロジェクトの地図

## 二つの入口

```text
./
├─ app.py, .streamlit/config.toml          ローカルStreamlit
├─ src/
│  ├─ video_processor.py, analysis_pipeline.py, posture_analysis.py
│  ├─ reference_{tab,images,pipeline,analysis,charts,store}.py
│  ├─ heart_rate_{monitor,ble,session,sync,store,running,capture,playback}.py
│  ├─ running_heart_rate_video.py, data_export.py, visualization.py
├─ main.py, camera.py, pose_estimator.py, form_analyzer.py, form_visualizer.py
├─ session_logger.py, compare_sessions.py   デスクトップの保存・試行間比較
├─ pelvis_analyzer.py, visualizer.py, data_logger.py  初期の補助モジュール
├─ models/, data/output/, output/, tests/, requirements.txt, README.md
└─ docs/research_study/                    本教材
```

`app.py:256 main` が画面を組む。`main.py:85 run` は別プログラムで、Streamlitはカメラのライブ画面ではない。Windows PowerShellで `py -3.11 -m venv .venv`（既存環境なら不要）、次を実行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --download-model
.\.venv\Scripts\python.exe -m streamlit run app.py
# デスクトップの動作確認は別途：
.\.venv\Scripts\python.exe main.py --list-cameras
.\.venv\Scripts\python.exe main.py --camera 0 --view-mode front
```

画面は `http://127.0.0.1:8501`（ホスト・容量・テレメトリは `.streamlit/config.toml`）。Python 推奨 3.11 とこのPCで確認した **3.13.2** は別。モデル既定は公式 Pose Landmarker Lite、`pose_estimator.py:15-23`。`--download-model` は明示したときだけ。

|技術|確認環境の版|実用途と根拠|
|---|---:|---|
|Streamlit|1.68.0|フォーム、セッション、タブ、表示 `app.py:44,256`|
|MediaPipe|0.10.35|推定 `pose_estimator.py:55-110`、`src/reference_images.py:104-146`|
|opencv-contrib-python|4.14.0.94|`cv2.VideoCapture`・色変換・描画 `src/video_processor.py:41`、`pose_estimator.py:81`|
|NumPy|2.5.5|角度と配列 `form_analyzer.py:28-37,148`|
|Pandas・Plotly|3.1.2 / 6.9.0|データ表と単位別のグラフ `app.py:198`、`src/heart_rate_running.py:27`|
|Pillow|12.3.0|静止画とEXIF `src/reference_images.py:76`|
|Bleak|3.1.0|WinRT経由のBLE `src/heart_rate_ble.py:79,194-278`|
|pytest|9.2.0|試験。`tests/`、[16](16_implementation_evidence.md)|
|SciPy・Matplotlib|1.18.1 / 3.11.2|環境で確認。アプリの該当 Python 実装で import は確認されず、解析実績として数えない|

## 機能一覧

|機能|実装状態|使用技術|ファイル・関数|説明|
|---|---|---|---|---|
|匿名セッション作成・再表示|実装|JSON・Streamlit|`src/data_export.py:127 create_session`／`app.py:44 project_page`|匿名ID、日付、条件。永続化はローカル|
|動画受領・区間選択|実装|OpenCV・一時フォルダ|`app.py:28 staged_uploads`, `:96 measure_page`／`src/video_processor.py:118 process_video`|MP4/MOV、開始含・終了除外。元動画を研究出力に保存しない|
|静止画推定|実装|Pillow・Tasks IMAGE|`src/reference_images.py:76 decode_photo`, `:104 ImagePoseEstimator`|Exif向き補正してから座標を取る|
|静止 N/A/P|実装|Tasks VIDEO、中央値|`src/analysis_pipeline.py:97 run_static_analysis`／`src/posture_analysis.py:190 analyze_postures`|1本の3区間又は3本。Nの共通スケール。手動ラベル|
|立位基準登録・保存|実装|静止画・中央値|`src/reference_pipeline.py:77 prepare_baseline`／`src/reference_store.py:114 save_baseline`|同じ匿名IDの別セッションでも選べる。元写真・EXIFが残る|
|静止画・走行と基準比較|実装、妥当性未検証|2D・Plotly|`src/reference_pipeline.py:109 evaluate_photo`, `:124 evaluate_running`|体幹角／腰相対位置。マーカー角は静止のみ|
|走行時の背面・側面|部分実装|Tasks VIDEO・2D|`src/running_heart_rate_video.py:28 _rear_sample`, `:49 analyze_running_video`／`form_analyzer.py:102 FormAnalyzer.analyze`|撮影方向で指標が違う。周期・3Dは未実装|
|心拍BLE|実装、実機受信未立証|Bleak・asyncio・Queue|`src/heart_rate_ble.py:91 BleHeartRateWorker`／`src/heart_rate_session.py:33 HeartRateSessionService`|検索・接続・通知・再接続。Pixel Watch実測BPMの成功証拠なし|
|心拍CSV／モック|実装|CSV・模擬発生器|`src/heart_rate_sync.py:68 import_samples`／`src/heart_rate_session.py:24 MockHeartRateSource`|モックは研究集計から除く|
|時刻同期|実装、実機精度未検証|UTC・単調時計・最近傍|`src/heart_rate_sync.py:147 synchronize`／`src/heart_rate_capture.py:20 read_capture`|許容外／既知欠損は空欄。機器間ドリフト補正なし|
|統計とグラフ|記述のみ|`statistics`・Plotly・OpenCV|`src/posture_analysis.py:174 _summarize`／`src/heart_rate_sync.py:227 summarize`／`src/heart_rate_running.py:27 synced_figure`|平均・中央値・ばらつき等。推測統計は未実装|
|品質管理|部分実装|しきい値・警告|`src/posture_analysis.py:54 _landmark`／`src/reference_analysis.py:91 analyze_sample`|欠損・低信頼度など。物理校正・臨床妥当性の代用にはならない|
|成果の保存|実装|CSV・JSON|`src/data_export.py:177 save_analysis`／`src/reference_store.py:178 save_comparison`／`src/heart_rate_store.py:198 save_recording`, `:250 save_sync`|用途で表が異なる。`session_logger.py:55 SessionLogger` は別経路|
|テスト|コード動作確認済み|pytest・AppTest・模擬BLE|`tests/test_static_app.py`、`tests/test_reference_tab.py`、`tests/test_heart_rate_app.py`|動作と人体での測定精度は別|

## データ処理フロー

```mermaid
flowchart TD
  S[app.py main / project_page] --> V[measure_page / staged_uploads]
  V --> V2[run_static_analysis → process_video → PoseEstimator.estimate]
  V2 --> A[analyze_postures] --> C[save_analysis: posture CSV + JSON]
  S --> P[reference_page / prepare_baseline]
  P --> P2[analyze_photos → decode_photo → ImagePoseEstimator.estimate]
  P2 --> P3[analyze_sample → aggregate_baseline → save_baseline]
  P3 --> R[evaluate_photo または evaluate_running]
  R --> R2[compare_sample / compare_running → save_comparison]
  S --> H[monitor_page]
  H --> H2[BLE notify → parse / Queue または import_samples]
  H2 --> H3[save_recording: heart_rate_raw.csv]
  S --> Z[running_heart_rate_page]
  R2 --> Z
  M[main.py run → SessionLogger.log: PC metrics + JSON] --> Z
  Z --> X[analyze_running_video / from_reference_comparison / read_capture]
  X --> Y[synchronize → summarize → save_sync]
  H3 --> Y
```

例：静止動画で `N: [0,2) s` を指定すると、PTS 2.000 s のフレームはNに入らない（`src/video_processor.py:149-156 process_video`）。同じ「N」でも、写真基準を選ぶタブと静止動画区間を指定するタブの計算は[別](04_measurement_formulas.md)。
