"""Exercise storage-level holdout rules independently of UI widget gating."""
import cv2
import pytest

from src.data_export import create_session
from src.nap_analysis import MARKER
from src.nap_store import (photo_fingerprint, records, register_baseline, save_calibration, save_photo_result,
                           save_training)
from test_nap_analysis import entry, reference, run_compare, samples
from test_nap_tab import photo, texture


def picture(i):
    return '.png', photo(i)[1]


def mirrored(i):
    ok, buf = cv2.imencode('.png', cv2.flip(texture(i), 1))
    assert ok
    return '.png', buf.tobytes()


def metadata():
    values = [entry(4), entry(6)]
    payload = reference(values)
    return dict(samples=[r['sample'] for r in values], aggregate=payload['aggregate'], model={'sha256': 'synthetic'},
                settings={}, name='synthetic', nap={'reference': payload['reference'], 'placements': [r['placement'] for r in values]})


def test_holdout_blocks_shared_photos_sessions_and_reuse_after_evaluation(tmp_path):
    train, holdout, other_train = (create_session(tmp_path, 'TEST', f'2026-12-0{i}', 'synthetic')['session_id'] for i in range(1, 4))
    bid = register_baseline(tmp_path, train, metadata(), [picture(1), picture(2)]).name
    with pytest.raises(ValueError, match='同一画像'):
        save_training(tmp_path, train, bid, [entry(4, 'N')], [mirrored(1)])
    assert photo_fingerprint(picture(3)[1]) == photo_fingerprint(mirrored(3)[1])
    batch = save_training(tmp_path, train, bid, samples(), [picture(i) for i in range(3, 9)])
    version = save_calibration(tmp_path, train, bid, [batch.name])
    _, fit = records(tmp_path, 'TEST', 'calibration')[0]

    def evaluate(session, image):
        e = entry(18)
        return save_photo_result(tmp_path, session, bid, image=image, sample=e['sample'], placement=e['placement'],
                                 result=run_compare(e, reference(), fit, mode=MARKER), truth='A',
                                 calibration_id=version.name, settings={}, mirrored=False)

    with pytest.raises(ValueError, match='別の測定セッション'):
        evaluate(train, picture(9))
    with pytest.raises(ValueError, match='同一画像'):
        evaluate(holdout, mirrored(3))
    saved = evaluate(holdout, picture(9))
    assert saved.is_dir()
    with pytest.raises(ValueError, match='同一画像'):
        evaluate(holdout, mirrored(9))
    with pytest.raises(ValueError, match='同じ測定セッション'):
        save_training(tmp_path, holdout, bid, [entry(4, 'N')], [picture(10)])
    with pytest.raises(ValueError, match='同じ測定セッション'):
        register_baseline(tmp_path, holdout, metadata(), [picture(11), picture(12)])
    with pytest.raises(ValueError, match='同一画像'):
        save_training(tmp_path, other_train, bid, [entry(4, 'N')], [picture(9)])
    save_training(tmp_path, other_train, bid, [entry(4, 'N')], [picture(13)])
    with pytest.raises(ValueError, match='同じ測定セッション'):
        evaluate(other_train, picture(14))  # Even when training is not in this frozen version.
    assert len(records(tmp_path, 'TEST', 'evaluation')) == 1


def test_training_must_use_same_anatomical_side(tmp_path):
    sid = create_session(tmp_path, 'TEST', '2026-12-01', 'synthetic')['session_id']
    bid = register_baseline(tmp_path, sid, metadata(), [picture(1), picture(2)]).name
    wrong = entry(4, 'N')
    wrong['sample']['side'] = 'right'
    with pytest.raises(ValueError, match='同じ解剖学的な側'):
        save_training(tmp_path, sid, bid, [wrong], [picture(3)])
    assert not records(tmp_path, 'TEST', 'training')
