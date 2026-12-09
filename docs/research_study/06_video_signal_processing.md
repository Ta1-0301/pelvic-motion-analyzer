# 06｜動画と信号：フレーム番号は時計ではない

OpenCVの `VideoCapture` はコンテナの動画をデコードする入口。FPSは秒当たりの画像数。定レート30 FPSなら間隔 `Δt≈1/30 s`、一方解析FPSはPCの処理速度で撮影時刻を決めない。サンプリング周波数は物理信号を観測する頻度で、動画と心拍では異なる。同じ30 FPSでもシャッターが遅ければ足がブレる。変動FPS（VFR）で `frame/FPS` だけを使うと時刻がずれる。

```text
ファイル → 1回目 grab＋時刻走査 → [開始,終了)のIDを確定 → 再デコード＋推論
                                   ↑時刻元はクリップ内で統一
```

`src/video_processor.py:41-64 _capture/_metadata/inspect_video` は公称FPS・解像度等を読む。`src/video_processor.py:93-115 _scan_timestamps` は `CAP_PROP_POS_MSEC` を走査、最初の時刻を引き秒にする。全部が実質得られなければ公称FPS代用と警告、一部欠損・重複・逆行は拒否。間隔が公称から `max(2ms,5%)` より外れるとVFR警告。`src/video_processor.py:118-191 process_video` は一部の参照／心拍新規解析の `require_constant_rate=True` で検出したVFR等を拒否（既定False；タイムスタンプ全欠損の代用は残る）。公称300秒、復号18,000・推論3,600の上限（`src/video_processor.py:20-22`）。例えば60 FPSの60秒は約3,600フレームで上限ぎりぎり。約6分の元動画をそのまま通せないため[10](10_experimental_design.md)の切り出し・タイムスタンプ管理が必要。

## 何をフィルタしているか

|場所|既定・処理|やっていないこと|
|---|---|---|
|`src/posture_analysis.py:190-206,260-274 analyze_postures`|窓5の**後方移動平均**。欠損・非増加時刻・0.5秒超のギャップで履歴をリセット。区間代表は平滑値でなく有効な生値の中央値|補間、周期補正、SGなし|
|`form_analyzer.py:68-81,191-200 analyze`|窓5の**後方移動中央値**、非有限値で履歴消去|Streamlitの平均フィルタと同じではない|
|`src/reference_analysis.py:91-166,215-229 analyze_sample/compare_running`|生値と品質ゲート。統計に中央値があっても移動中央値ではない|心拍を平滑化したり、フォームの欠測を埋めたりしない|
|`src/posture_analysis.py:45-46,54-79,82-162`、`src/reference_analysis.py:17-29,108-128`|有限・画面内・信頼度既定 .5、既定4画像幅/秒のジャンプ基準、前者は足部変化2%を警告|身体に実在する速い動きと誤検出を完全には識別しない|
|`src/reference_images.py:148 blur_score`|Laplacianの分散に基づく画像の鮮明さの目安、閾値100は `:22`|医療的精度、ノイズ分散の直接測定ではない|

移動平均は `y[n]=(x[n]+…+x[n−4])/5`（初期はある分だけ）、中央値は窓の中央順位。例 `[4,4,40,4,4]` は平均11.2、中央値4。40が誤検出なら中央値が強いが、真の短いピークなら消える。30 FPSで5点窓の最古〜最新の間隔は約0.133秒。移動平均の定常な遅れは対称な重みなら約2フレーム ≈0.067秒、中央値の位相遅れを同じ式で断定しない。FPSが変わると時間幅も変わる。元データ・欠損率・設定を保存し、別窓でも結論が変わらないか感度分析する。固定窓や .5 のしきい値が研究上妥当かは未検証。

ローパスは速い変動を弱める考え方で、移動平均も一種。専用Butterworth等の設計は未使用。Savitzky–Golayは近傍に低次多項式を当てて形状を保ちやすくする手法だが未実装。SciPyがインストールされていることと使用は別。欠損は0でない。`N/A`、CSV空欄／デスクトップの`NaN`を消さず理由を報告する（[16](16_implementation_evidence.md)）。出典：OpenCV（継続更新）[VideoCapture properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html)、SciPy（継続更新）[Savitzky–Golay](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)。
