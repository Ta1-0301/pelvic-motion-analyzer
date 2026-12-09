"""AppTest exercises the actual UI and storage using synthetic imagery and landmarks."""
import csv
import json

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

import app
from src import reference_pipeline
from src.data_export import create_session
from src.nap_store import records
from src.nap_tab import TAB
from src.reference_store import list_baselines
from test_nap_analysis import pose


class StubPose:
    last_error = None

    def __init__(self, *args, **kwargs):
        pass

    def estimate(self, *args):
        return pose().landmarks

    def close(self):
        pass


def texture(i):
    yy, xx = np.indices((240, 320))
    return np.repeat((20 + i + ((xx // 8 + yy // 8) % 2) * 155).astype('uint8')[:, :, None], 3, axis=2)


def photo(i):
    ok, data = cv2.imencode('.png', texture(i))
    assert ok
    return f'shot{i}.png', data.tobytes(), 'image/png'


def widget(elements, label):
    return next(w for w in elements if w.label == label)


def check_setup(at, base=False):
    labels = ['選択した身体側がカメラに近く、真横から全身が写っている', '水準器・基準線などでカメラの水平を確認した']
    if not base:
        labels.append('基準と比較で撮影角度・カメラの高さ・距離が概ね同じ')
    for label in labels:
        widget(at.checkbox, label).check()
    at.run()


def marker_controls(block):
    widget(block.checkbox, '同じ解剖学的な側に貼った ASIS・PSIS が両方見える').check()


def numeric_controls(block):
    widget(block.radio, 'マーカー座標の入力').set_value('座標入力')


def marks(block, dy, label=None):
    for tag, v in zip(('ASIS X', 'ASIS Y', 'PSIS X', 'PSIS Y', '1点あたりの位置指定誤差（原寸 px）'),
                      (250, 110 + dy, 150, 110, .2)):
        widget(block.number_input, tag).set_value(v)
    if label:
        widget(block.selectbox, '撮影時に付けた正解ラベル').select(label)


def shot(at, i):
    return widget(at.expander, f'shot{i}.png')


def click(at, label):
    widget(at.button, label).click().run()
    assert not at.exception and not at.error, list(at.error)


def operate(at, option):
    widget(next(t for t in at.tabs if t.label == TAB).radio, '操作').set_value(option).run()
    assert not at.error and not at.exception


def test_register_calibrate_evaluate_export_and_video(monkeypatch, tmp_path):
    from src import nap_video_tab

    output = tmp_path / 'local'
    train = create_session(output, 'U01', '2026-12-01', 'synthetic training')
    holdout = create_session(output, 'U01', '2026-12-02', 'synthetic evaluation')
    model = tmp_path / 'model.task'
    model.write_bytes(b'synthetic')
    monkeypatch.setattr(app, 'OUTPUT', output)
    monkeypatch.setattr(app, 'DEFAULT_MODEL', model)
    monkeypatch.setattr(reference_pipeline, 'ImagePoseEstimator', StubPose)
    monkeypatch.setattr(nap_video_tab, 'PoseEstimator', StubPose)
    at = AppTest.from_string('import app; app.main()', default_timeout=25)
    at.session_state['workspace_tab'] = TAB
    at.session_state['active_session'] = train['session_id']
    at.run()
    widget(at.file_uploader, '基準写真（1〜8枚）').set_value([photo(1)]).run()
    check_setup(at, base=True)
    marker_controls(shot(at, 1))
    at.run()
    numeric_controls(shot(at, 1))
    at.run()
    marks(shot(at, 1), 0)
    at.run()
    click(at, '基準写真を解析して登録')
    baseline, = list_baselines(output, 'U01')
    assert baseline['nap']['reference']['angle'] == 0
    assert baseline['samples'][0]['image_path'] == 'sample-0.png'
    assert len(baseline['samples'][0]['landmarks']) == 33

    operate(at, 'N・A・P 校正')
    items = [(2, -2, 'N'), (3, 2, 'N'), (4, 30, 'A'), (5, 32, 'A'), (6, -30, 'P'), (7, -32, 'P')]
    widget(at.file_uploader, '校正写真（1〜8枚／回、追加可）').set_value([photo(i) for i, _, _ in items]).run()
    check_setup(at)
    for i, _, _ in items:
        marker_controls(shot(at, i))
    at.run()
    for i, _, _ in items:
        numeric_controls(shot(at, i))
    at.run()
    for i, dy, label in items:
        marks(shot(at, i), dy, label)
    at.run()
    click(at, 'ラベル付き校正写真を解析して登録')
    click(at, '被験者別校正を実行')
    _, version = records(output, 'U01', 'calibration')[0]
    assert version['input_session_ids'] == [train['session_id']]
    operate(at, '判定精度の検証・出力')
    assert any('まだ評価データ' in item.value for item in at.info) and not at.get('download_button')

    widget(at.sidebar.selectbox, '対象セッション').select(holdout['session_id']).run()
    operate(at, '比較画像の解析')
    widget(at.file_uploader, '比較画像').set_value(photo(8)).run()
    check_setup(at)
    marker_controls(shot(at, 8))
    at.run()
    numeric_controls(shot(at, 8))
    at.run()
    marks(shot(at, 8), 31)
    widget(at.selectbox, '独立した評価用の正解ラベル（任意）').select('A')
    at.run()
    click(at, '比較画像を自動解析')
    assert any('A（基準より前傾）' in item.value for item in at.markdown)
    click(at, '正解ラベル付きで評価に登録')
    path, record = records(output, 'U01', 'evaluation')[0]
    assert record['row']['ground_truth_label'] == record['row']['predicted_label'] == 'A'
    assert record['placement']['markers']['asis'] == [250, 141]
    assert (path / 'image.png').read_bytes() == photo(8)[1]
    with (path / 'classification.csv').open(encoding='utf-8-sig') as stream:
        assert next(csv.DictReader(stream))['calibration_version'] == version['calibration_version']
    operate(at, '判定精度の検証・出力')
    assert widget(at.metric, 'Accuracy（判定保留を外れに含む）').value == '100.0%'
    click(at, '精度集計をローカルに保存')
    report, _ = records(output, 'U01', 'report')[0]
    assert (report / 'confusion_matrix.csv').is_file() and (report / 'validation_by_class.csv').is_file()

    operate(at, '比較画像の解析')
    widget(at.radio, '比較画像の解析モード').set_value('pose_only').run()
    widget(at.file_uploader, '比較画像').set_value(photo(9)).run()
    check_setup(at)
    click(at, '比較画像を自動解析')
    assert any('姿勢変化のみ' in item.value for item in at.markdown)
    click(at, '比較結果を保存')
    _, record = records(output, 'U01', 'comparison')[0]
    assert record['row']['comparison_pelvic_angle'] is record['row']['predicted_label'] is None

    operate(at, 'ランニング動画との連携')
    clip = tmp_path / 'test_nap.mp4'
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), 10, (320, 240))
    assert writer.isOpened()
    for i in range(4):
        writer.write(texture(10+i))
    writer.release()
    widget(at.file_uploader, '走行動画（MP4 / MOV）').set_value((clip.name, clip.read_bytes(), 'video/mp4')).run()
    check_setup(at)
    click(at, '選択区間を VIDEO モードで解析')
    widget(at.checkbox, '静止校正の境界を走行フレームに探索的に適用する').check().run()
    expander = 'このフレームの ASIS・PSIS を指定'
    marker_controls(widget(at.expander, expander))
    at.run()
    numeric_controls(widget(at.expander, expander))
    at.run()
    marks(widget(at.expander, expander), 31)
    widget(at.selectbox, '外部基準による正解ラベル（走行評価用、任意）').select('A')
    at.run()
    click(at, 'フレームの指定を反映')
    click(at, '走行連携の結果をローカルに保存')
    saved, = records(output, 'U01', 'running')
    path, result = saved
    assert result['summary']['valid_angles'] == 1 and result['summary']['total_frames'] == 4
    assert result['validation']['images'] == 1 and result['validation']['accuracy'] == 1
    assert json.loads((path / 'metadata.json').read_bytes())['provenance']['placements']['0']['confirmed']
    assert (path / 'running_validation.csv').is_file()
    assert len(records(output, 'U01', 'evaluation')) == 1
