# 12｜先行研究：原文に戻れる引用メモ

調査日：2026-12-04。本文・公式ページの該当箇所を確認。参照できた作業ツリーにスライド原稿や文献一覧は見つからなかったため、スライドのページ・書き方自体は未確認。依頼文にある `r = 0.35` と `22人` はそれぞれ下記の原文に照合した。同じ研究の数値ではない。

## Van Hooren et al. (2024) — 走行の運動学とランニングエコノミー

Bas Van Hooren, Ivan Jukic, Maartje Cox, Koen G. Frenken, Iker Bautista, Isabel S. Moore. *Sports Medicine*, [本文](https://doi.org/10.1007/s40279-024-01997-3)、[訂正（2025公開、Fig. 8の2点）](https://doi.org/10.1007/s40279-024-02157-3)。**単一の実験ではなく**観察研究の系統レビュー・メタ分析。平地相当（トレッドミルでは0–1%）、一定速度・最大下、健康な18–65歳を対象とする適格条件。計51研究・1,115人（全アウトカムを通じた総数であり、r=.35だけのnではない）。速度・対象・機器は研究ごとに異なり、3D動作計測、計装トレッドミル／床反力計などが含まれる。酸素／エネルギーコストの単位・算出も研究間で違う（§2、§3.2）。相関をFisherのzへ変換し、多層メタ分析とメタ回帰、リスク・GRADE評価を行う。

- **r = 0.35 の原文**（§3.5、§4.2、補足 S6 Fig. S1）：**骨盤・体幹・重心の鉛直方向の上下動が大きいほど、酸素／エネルギーコストが高い（REが悪い）**という、統計的に有意な中程度の関連。上下動は角度でなく位置の変動。コストを指標にしているから正のrは「大きいほどコスト高」。骨盤**前傾角**、腰の前後比、**心拍**との相関ではない。この要約では補足図の当該CI・解析内人数は転記しない。
- 対照例：ピッチは `r = −0.20`（95% CI `−0.35〜−0.05`）、接地時間は `r = −0.02`（`−0.15〜0.12`；本文要旨）。全てのフォーム指標が有意という結論ではない。観察研究・測定定義や速度の違い・平地限定から因果や本研究への数値の移植はできない。本アプリの2D腰中点変動はこの論文の複数の上下動定義と同一でない（`form_analyzer.py:180-189 FormAnalyzer.analyze`）。

## Kovše et al. (2026) — トレッドミルでの骨盤の3D運動

Jaka Kovše, Irinej Papuga, Miha Drobnič, Ahsen Buyukaslan, Nina Verdel, Vojko Strojnik, Matej Supej。*Frontiers in Sports and Active Living*, 2026-01-15刊行。[本文](https://doi.org/10.3389/fspor.2025.1721641)（DOI文字列の2025と刊行年は別）、[訂正（著者貢献記述）](https://doi.org/10.3389/fspor.2026.2010170)。

|確認項目|原著本文|
|---|---|
|目的・人数|速度・傾斜・疲労と骨盤の水平回旋・前後傾・左右傾斜。女性のレクリエーションランナー25人を登録、記録不備3人除外、**22人を解析**（§2.1、§2.4）。本研究の被験者数ではない|
|実験|平地10・12・14 km/h、10 km/hの5%・10%勾配。ランダム順の1分試行5種を疲労負荷の前後に各1セット。間に30分・心拍予備量80%の負荷を用いた（§2.2）。本研究の6分・N/A/Pの計画とは異なり、負荷を再現することは勧めない|
|器材・座標|Qualisys Oqus赤外線12台、180 Hz、反射マーカー。両ASISと仙椎S2を使った3D骨盤平面（Fig. 2）。心拍は胸ストラップ Polar H10。Qualisys Track Manager、Visual3D、MATLAB R2024b。MediaPipe HIPや本アプリの片側ASIS–PSIS画像角とは違う|
|統計|接地・離地、ピークと可動域 `ROM=max−min`。約22,500ステップは人数でない。指標別線形混合効果モデル、参加者ランダム効果、速度・傾斜・疲労・脚側等。Python 3.12でstatsmodels/SciPy（§2.4–2.5）|
|結果例|接地時前傾β₀、基準（疲労前10 km/h、0%）に対する12 km/hの推定差 `+0.82°`, `p=.02`, 95% CI `[.12,1.51]`（Table 2・§3.1）。10%勾配×疲労の前傾ROM βrom の交互作用 `−0.5°`, `p=.02`, CI `[−1.0,−.01]`（§3.3）。「前傾で心拍／REが改善」とは示していない|
|限界・本研究との関係|女性レクリエーションランナー、トレッドミル特有、疲労順序などから一般化に注意。本研究では速度・傾斜・順序を統制する根拠になるが、2Dの同じ精度を保証しない|

```text
Van Hooren：上下動 ↔ 酸素／エネルギーコスト
Kovše     ：速度・勾配・疲労 ↔ 3Dの骨盤運動
本研究案  ：N/A/Pという姿勢指示 ↔ 2Dの映像指標＋観測BPM（実測結果は未提示）
```

## Google公式資料とBlazePose原著

- Google（継続更新、2026-12-04参照）[Pose Landmarker overview](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)・[Python guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)。開発者向け仕様であり人体計測の検証論文ではない。人検出＋ランドマーク推定、33点、画像座標と推定world座標、3つの処理モードを説明する。HIPは23/24、ASIS/PSISは定義にない。アプリは `pose_estimator.py:55-110 PoseEstimator` のVIDEO と `src/reference_images.py:104-146 ImagePoseEstimator` のIMAGEのみ。
- Valentin Bazarevsky, Ivan Grishchenko, Karthik Raveendran, Tyler Zhu, Fan Zhang, Matthias Grundmann (2020), *BlazePose: On-device Real-time Body Pose tracking*, [arXiv:2006.10204](https://arxiv.org/abs/2006.10204)（原著プレプリント）。目的は単一人物の端末内リアルタイム姿勢推定。検出→追跡、33点、熱マップ教師と座標回帰。検証はARとヨガ／フィットネス各1,000枚（各画像1–2人）、手動注釈した共通のCOCO 17点、PCK@0.2＝2D誤差が胴体サイズ20%未満の率。Table 1のLiteはAR 79.6／ヨガ 77.6。Pixel 2実行の性能を報告するが、本アプリのPC、現在の `.task` の同一性、角度誤差や走行中精度はその表から分からない。人の臨床的な骨盤角を参照測定した試験ではない。
- 補助資料：Barnes & Kilding (2015) [RE計測のレビュー](https://doi.org/10.1186/s40798-015-0007-y)、Preece et al. (2008) [骨盤形状の個人差と体表ランドマーク角](https://doi.org/10.1179/106698108790818459)。詳細は[03](03_pelvic_biomechanics.md)、[09](09_running_economy.md)。

**スライド照合の残件**：手元のスライドを確認できたら、rの横に変数と単位、22人の横に原著の対象と条件を置く。発表の「自分たちの結果」領域には、計画・架空計算例・ソフトウェア試験・先行研究の数値を混ぜない。
