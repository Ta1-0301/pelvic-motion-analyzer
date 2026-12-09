"""N/A/P workspace integrated with the existing participant/session sidebar."""
from dataclasses import asdict

import cv2
import pandas as pd
import streamlit as st

from .com_calibration_ui import image_point_picker
from .data_export import list_sessions
from .nap_analysis import LABELS, MARKER, POSE_ONLY, baseline_reference, compare, marker_measurement
from .nap_store import (load_result, records, register_baseline, save_calibration, save_photo_result,
                        save_training, save_validation_report, validation_exports)
from .nap_visualization import annotated_photo
from .reference_analysis import aggregate_baseline, warning_text
from .reference_images import decode_photo
from .reference_pipeline import MAX_PHOTOS, _metadata, _model_metadata, analyze_photos
from .reference_store import list_baselines, load_baseline
from .reference_tab import _format, _settings

TAB = 'N・A・P姿勢判定・検証'
PHOTO_TYPES = ['jpg', 'jpeg', 'png']
ERRORS = (OSError, ValueError, RuntimeError, cv2.error)
TAG = {'N': 'N（普段の立位に近い）', 'A': 'A（基準より前傾）', 'P': 'P（基準より後傾）'}


def marker_input(image, key):
    if not st.checkbox('同じ解剖学的な側に貼った ASIS・PSIS が両方見える', key=f'{key}_confirmed'):
        return None
    st.caption('ASIS が前側・PSIS が後側。服のしわや HIP ランドマークで代用しないでください。')
    method = st.radio('マーカー座標の入力', ('クリック', '座標入力'), horizontal=True, key=f'{key}_method')
    h, w = image.shape[:2]
    if method == 'クリック':
        st.caption('画像を ASIS → PSIS の順にクリックします。')
        points = image_point_picker(image, f'{key}_picker', ['ASIS', 'PSIS'])
    else:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=360)
        st.caption('EXIF 補正後の原寸ピクセルで入力：左上が (0, 0)。')
        fields = st.columns(4)
        values = [col.number_input(label, 0, limit - 1, value=None, step=1, key=f'{key}_{label}')
                  for col, label, limit in zip(fields, ('ASIS X', 'ASIS Y', 'PSIS X', 'PSIS Y'), (w, h, w, h))]
        points = [values[:2], values[2:]] if None not in values else []
    radius = st.number_input('1点あたりの位置指定誤差（原寸 px）', min_value=.1, value=None, step=.5,
                             help='拡大して複数回指して、考えられるずれを大きめに入力。骨の触診・皮膚移動の誤差はこれで補正できません。',
                             key=f'{key}_radius')
    if len(points) != 2 or radius is None:
        st.info('2点と、想定する位置指定誤差を入力してください。未完成の画像は骨盤角を使用しません。')
    return dict(markers=dict(zip(('asis', 'psis'), points)) if len(points) == 2 else None, radius_px=radius, confirmed=True)


def _decode(upload):
    photo = decode_photo(upload.getvalue())
    if photo.suffix not in ('.jpg', '.png'):
        raise ValueError('JPG・JPEG・PNG のいずれかを指定してください。')
    return photo


def _photo_options(upload, key, mode, label_required=False):
    photo = _decode(upload)
    with st.expander(upload.name, expanded=not label_required):
        label = st.selectbox('撮影時に付けた正解ラベル', LABELS, index=None, key=f'{key}_label') if label_required else None
        stamp = st.text_input('撮影日時（任意。空欄は EXIF を参照）', placeholder='2026-12-02T14:30:00+09:00',
                              key=f'{key}_stamp')
        placement = marker_input(photo.image, key) if mode == MARKER else None
    return placement, stamp, label


def _mirrored(key):
    return st.checkbox('入力画像がデジタル左右反転されている', key=f'{key}_mirror',
                       help='体の向きは表示された画像の方向、解剖学的な側は実際の身体側を指定します。')


def _settings_match(settings):
    return settings.full_body_confirmed and settings.level_confirmed and settings.comparable_setup_confirmed


def _check_model(baseline, model, mode='IMAGE'):
    current = _model_metadata(model, mode)
    if any(current[key] != baseline['model'][key] for key in ('sha256', 'mediapipe')):
        raise ValueError('基準とモデルまたは MediaPipe の版が異なります。同じ環境で基準を登録し直してください。')
    return current


def _photos(uploads, options, settings, model, mirrored):
    result, images = analyze_photos([(upload.getvalue(), None, stamp) for upload, (_, stamp, _) in zip(uploads, options)],
                                    settings, model, mirrored=mirrored)
    return [dict(sample=s, placement=placement, label=label) for s, (placement, _, label) in zip(result, options)], images


def _batch_upload(key, caption):
    uploads = st.file_uploader(caption, PHOTO_TYPES, accept_multiple_files=True, max_upload_size=20, key=key)
    if len(uploads) > MAX_PHOTOS or sum(file.size for file in uploads) > 80 * 1024 * 1024:
        st.warning(f'一度に {MAX_PHOTOS} 枚、合計 80 MiB までです。')
        return []
    return uploads


def _baseline_register(root, session, model, key):
    st.info('普段どおりの自然な立位は、必ずしも解剖学的なニュートラルではありません。別々に撮った複数枚を推奨します。')
    uploads = _batch_upload(f'{key}_uploads', '基準写真（1〜8枚）')
    if not uploads:
        return
    settings = _settings(key)
    mirrored = _mirrored(key)
    name = st.text_input('基準の名前（任意）', max_chars=80, key=f'{key}_name')
    options = [_photo_options(file, f'{key}_{file.file_id}_{i}', MARKER) for i, file in enumerate(uploads)]
    st.caption('登録すると顔・EXIF を含む原画像をこの PC に保存します。使用の許可を得た写真だけを登録してください。')
    if st.button('基準写真を解析して登録', key=f'{key}_register'):
        if not settings.full_body_confirmed or not settings.level_confirmed:
            raise ValueError('基準写真の側面全身とカメラ水平を確認してください。')
        with st.spinner('MediaPipe IMAGE モードで基準写真を解析中…'):
            entries, images = _photos(uploads, options, settings, model, mirrored)
            samples = [row['sample'] for row in entries]
            eligible = [i for i, sample in enumerate(samples) if not {'blur', 'inference_error'}.intersection(sample['quality_flags'])
                        and all(sample['metrics'][field] is not None for field in ('trunk_angle_deg', 'hip_relative_position'))]
            if not eligible:
                raise ValueError('鮮明で肩・腰・脚・足部を測定できる側面全身写真がありません。')
            ref = baseline_reference(entries)
            # Preserve the legacy reference metadata contract, including accepted manual markers.
            for row in entries:
                angle, _, _ = marker_measurement(row['sample'], row['placement'])
                if angle is not None:
                    row['sample']['markers'] = row['placement']['markers']
                    row['sample']['metrics']['pelvic_angle_deg'] = angle
            aggregate = aggregate_baseline([samples[i] for i in eligible])
            aggregate.update(representative_index=eligible[aggregate['representative_index']], sample_count=len(samples))
            metadata = _metadata(settings, model, 'IMAGE', warning_text({f for s in samples for f in s['quality_flags']}))
            metadata.update(name=name.strip(), samples=samples, aggregate=aggregate,
                            nap=dict(reference=ref, placements=[e['placement'] for e in entries], mirrored=mirrored))
            path = register_baseline(root, session['session_id'], metadata, images)
        st.success(f'基準を登録しました：{path.name}（有効マーカー角 {ref["valid_count"]} 枚）')


def _fit(root, session, baseline, model, key):
    participant, sid, bid = session['participant_id'], session['session_id'], baseline['baseline_id']
    st.caption('同じ被験者・カメラ位置・高さ・距離・身体側で、N / A / P をそれぞれ撮り直した画像を用意してください。精度評価用には別の撮影セッションを作成してください。')
    uploads = _batch_upload(f'{key}_uploads', '校正写真（1〜8枚／回、追加可）')
    if uploads:
        settings = _settings(key, baseline['settings'])
        mirrored = _mirrored(key)
        options = [_photo_options(file, f'{key}_{file.file_id}_{i}', MARKER, True) for i, file in enumerate(uploads)]
        if st.button('ラベル付き校正写真を解析して登録', disabled=not all(opt[2] for opt in options), key=f'{key}_upload'):
            if not _settings_match(settings) or settings.confidence != baseline['settings']['confidence']:
                raise ValueError('撮影条件を確認し、検出しきい値は基準と同じ設定にしてください。')
            _check_model(baseline, model)
            with st.spinner('校正写真を解析中…'):
                entries, images = _photos(uploads, options, settings, model, mirrored)
                for entry in entries:
                    angle, error, reason = marker_measurement(entry['sample'], entry['placement'])
                    entry.update(angle=angle, uncertainty_deg=error, quality_reason=reason, settings=asdict(settings), mirrored=mirrored)
                save_training(root, sid, bid, entries, images)
            st.success('校正写真を登録しました。有効件数と品質理由を下で確認してください。')
    library = {path.name: data for path, data in records(root, participant, 'training') if bid == data['baseline_id']}
    if not library:
        return
    labels = {ref: f'{item["timestamp"][:19]} · {len(item["photos"])} 枚 · {ref[-6:]}' for ref, item in library.items()}
    selected = st.multiselect('校正に使う登録セット', list(library), default=list(library), format_func=labels.get,
                              key=f'{key}_sets_{next(iter(library))}')
    rows = [dict(label=p['label'], marker_angle_deg=p['angle'], uncertainty_deg=p['uncertainty_deg'], quality=p['quality_reason'] or '有効')
            for ref in selected for p in library[ref]['photos']]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    if st.button('被験者別校正を実行', disabled=not selected, key=f'{key}_fit'):
        path = save_calibration(root, sid, bid, selected)
        st.success(f'校正を保存しました：{path.name}')


def _calibration(root, participant, baseline, key):
    choices = {path.name: data for path, data in records(root, participant, 'calibration') if data['baseline_id'] == baseline['baseline_id']}
    if not choices:
        st.info('校正未実施：角度は比較できますが N・A・P は判定保留です。')
        return None
    version = st.selectbox('校正版', list(choices), key=f'{key}_version')
    result = choices[version]
    st.caption(f'A 境界：+{result["threshold_A"]:.2f}° ／ P 境界：−{result["threshold_P"]:.2f}°。角度誤差範囲を含めて判定します。')
    with st.expander('校正に使った角度差の分布（基準からの °）'):
        st.dataframe(pd.DataFrame([dict(label=tag, **result['bands'][tag]) for tag in LABELS]), hide_index=True)
        st.caption('low / high は各画像と基準の指定誤差を含む範囲です。小標本の観測範囲であり、信頼区間ではありません。')
    if result['overlaps']:
        st.warning('重複した校正範囲：' + '、'.join(result['overlaps']) + '。重複付近は判定保留になります。')
    return result


def _comparison_view(reference, images, sample, image, placement, row):
    mode = row['mode']
    ix = reference['nap']['reference']['representative_index'] if mode == MARKER else None
    if ix is None:
        ix = reference['aggregate']['representative_index']
    old = reference['samples'][ix]
    columns = st.columns(2)
    marks = reference['nap']['placements'][ix] if mode == MARKER else None
    columns[0].image(annotated_photo(decode_photo(images[ix]).image, old, marks), caption='基準の代表写真（集計角は中央値）', width='stretch')
    columns[1].image(annotated_photo(image, sample, placement), caption='比較画像', width='stretch')
    if mode == MARKER:
        a, b, c = st.columns(3)
        a.metric('基準骨盤マーカー角', _format(row['baseline_pelvic_angle'], '°'))
        b.metric('比較骨盤マーカー角', _format(row['comparison_pelvic_angle'], '°'))
        c.metric('骨盤マーカー角差', _format(row['delta_pelvic_angle'], '°', signed=True))
        if row['delta_uncertainty_deg'] is not None:
            st.caption(f'判定に使う角度の幅：±{row["delta_uncertainty_deg"]:.2f}°（位置指定誤差・基準写真間のばらつきを含む。解剖学的位置や投影の誤差は含まない）')
    a, b, c, d = st.columns(4)
    a.metric('体幹角', _format(row['trunk_angle'], '°', signed=True))
    b.metric('体幹角差', _format(row['delta_trunk_angle'], '°', signed=True))
    c.metric('腰の相対位置（脚長比）', _format(row['hip_relative_position'], signed=True, decimals=3))
    d.metric('腰の移動（脚長の%）', _format(row['hip_displacement_percent'], '%', signed=True))
    status = row['classification_status']
    title = TAG.get(row['predicted_label']) or ('姿勢変化のみ（N・A・P は判定しません）' if status == 'pose_change_only' else '判定保留')
    st.markdown(f'**{title}**')
    st.write(row['reason'])
    quality = '測定可' if row['measurement_quality'] == 'usable' else '不足'
    st.caption(f'測定品質：{quality} ／ 姿勢検出指標：{row["pose_quality_score"]:.2f}（判定確率ではありません）')
    for warning in warning_text(row['quality_flags']):
        st.warning(warning)


def _compare_photo(root, session, baseline, images, calibration, model, key):
    bid, sid, participant = baseline['baseline_id'], session['session_id'], session['participant_id']
    mode = st.radio('比較画像の解析モード', (MARKER, POSE_ONLY), horizontal=True, key=f'{key}_mode',
                    format_func=lambda x: 'ASIS・PSIS マーカーによる角度判定' if x == MARKER else 'MediaPipe のみの姿勢変化分析')
    st.caption('マーカーなしの腰位置や体幹角は、骨盤の前傾・後傾を直接示しません。')
    upload = st.file_uploader('比較画像', PHOTO_TYPES, max_upload_size=20, key=f'{key}_upload')
    if upload:
        key = f'{key}_{upload.file_id}_{mode}'
        settings = _settings(key, baseline['settings'])
        mirrored = _mirrored(key)
        placement, stamp, _ = _photo_options(upload, key, mode)
        tolerance = (0., 0.)
        if mode == POSE_ONLY:
            st.caption('以下は姿勢変化の表示許容幅で、分類境界ではありません。')
            tolerance = (st.number_input('体幹角差の表示許容幅（°）', min_value=0., value=0., key=f'{key}_trunk'),
                         st.number_input('腰の移動の表示許容幅（脚長の%）', min_value=0., value=0., key=f'{key}_hip'))
        ver = calibration['calibration_version'] if calibration and mode == MARKER else None
        truth = None
        if ver and sid not in calibration['input_session_ids']:
            truth = st.selectbox('独立した評価用の正解ラベル（任意）', LABELS, index=None, key=f'{key}_truth',
                                 help='予測を見る前に、撮影時に記録した独立ラベルを入力します。')
        elif ver:
            st.info('このセッションは基準・校正に使用済みです。精度評価は別の測定セッションで登録してください。')
        signature = (key, sid, bid, ver, settings, placement, stamp, mirrored, tolerance, truth)
        if st.button('比較画像を自動解析', key=f'{key}_analyze'):
            st.session_state.pop('nap_pending', None)
            _check_model(baseline, model)
            if settings.confidence != baseline['settings']['confidence']:
                raise ValueError('検出しきい値は基準と同じ設定にしてください。')
            with st.spinner('MediaPipe IMAGE モードで比較画像を解析中…'):
                entries, media = _photos([upload], [(placement, stamp, None)], settings, model, mirrored)
                sample = entries[0]['sample']
                row = compare({'reference': baseline['nap']['reference'], 'aggregate': baseline['aggregate']}, sample,
                              placement, calibration, mode=mode, comparable=_settings_match(settings),
                              trunk_tolerance=tolerance[0], hip_tolerance=tolerance[1])
                st.session_state['nap_pending'] = signature, sample, row, media[0][0]
        pending = st.session_state.get('nap_pending')
        if pending and pending[0] == signature:
            _, sample, row, extension = pending
            _comparison_view(baseline, images, sample, _decode(upload).image, placement, row)
            if st.button('比較結果を保存' if truth is None else '正解ラベル付きで評価に登録', key=f'{key}_save'):
                path = save_photo_result(root, sid, bid, image=(extension, upload.getvalue()), sample=sample,
                                         placement=placement, result=row, truth=truth, calibration_id=ver,
                                         settings=asdict(settings) | {'display_tolerance': tolerance}, mirrored=mirrored)
                st.session_state.pop('nap_pending', None)
                st.success(f'保存しました：{path.name}')
    previous = [(path, entry) for role in ('evaluation', 'comparison') for path, entry in records(root, participant, role)
                if entry['baseline_id'] == bid and entry['session_id'] == sid]
    if previous:
        with st.expander('このセッションの保存済み比較画像・分類 CSV'):
            choices = dict((path.name, (path, entry)) for path, entry in previous)
            selected = st.selectbox('保存済みの比較', sorted(choices, reverse=True), key=f'{key}_previous')
            path, entry = choices[selected]
            st.download_button('分類 CSV を取得', (path / 'classification.csv').read_bytes(), file_name='classification.csv',
                               mime='text/csv', key=f'{key}_csv', on_click='ignore')
            _comparison_view(baseline, images, entry['sample'], load_result(path, entry), entry['placement'], entry['row'])


def validation_view(stats, unit='枚'):
    st.write(f'評価対象：{stats["images"]} {unit} ／ 被験者：{stats["participants"]} 人 ／ セッション：{stats["sessions"]} 件')
    a, b, c = st.columns(3)
    a.metric('Accuracy（判定保留を外れに含む）', _percent(stats['accuracy']))
    b.metric('判定済みのみの Accuracy', _percent(stats['classified_accuracy']))
    c.metric('判定保留率', _percent(stats['abstention_rate']))
    st.caption('混同行列：行＝正解、列＝予測。判定保留は行列に入れずクラス表で別計上。Recall・F1 では判定保留は正解に届かなかった件数に含みます。分母なしは空欄です。')
    st.dataframe(pd.DataFrame(stats['matrix']).set_index('actual'))
    st.dataframe(pd.DataFrame(stats['classes']), hide_index=True)


def _percent(value):
    return '—' if value is None else f'{value:.1%}'


def _validation(root, session, baseline, calibration, key):
    st.caption('静止画像だけの評価。評価画像は学習に入れません。できれば撮影日も分け、別に撮影・記録した正解を使用し、評価を見て校正を調整しないでください。')
    scope = st.radio('評価対象', ('選択中の校正版のみ', '全被験者・すべての保存済み校正版'), horizontal=True, key=f'{key}_scope')
    participant = session['participant_id']
    if scope == '選択中の校正版のみ':
        rows = [r['row'] for _, r in records(root, participant, 'evaluation')
                if calibration and r['row']['calibration_version'] == calibration['calibration_version']]
    else:
        participants = {item['participant_id'] for item in list_sessions(root)}
        rows = [r['row'] for p in sorted(participants) for _, r in records(root, p, 'evaluation')]
        st.caption('参加者・校正版の異なる評価を画像単位で集計します。単一モデルの精度ではありません。')
    stats, tables = validation_exports(rows)
    if stats is None:
        st.info('独立した評価セッションで正解ラベル付きの比較画像を登録すると、混同行列と精度が表示されます。まだ評価データはありません。')
        return
    validation_view(stats)
    st.warning('少数・同一被験者内の画像は独立とは限りません。Accuracy だけで分類精度や他者への適用性を主張できません。')
    for name, payload in tables.items():
        st.download_button(name, payload, file_name=name, mime='text/csv', key=f'{key}_{name}', on_click='ignore')
    if st.button('精度集計をローカルに保存', key=f'{key}_save'):
        path = save_validation_report(root, session['session_id'], baseline['baseline_id'], rows)
        st.success(f'保存しました：{path.name}')


def nap_page(root, session, model, stage):
    st.header(TAB)
    if not session:
        st.info('「プロジェクト管理」で匿名の被験者 ID とセッションを作成し、サイドバーで対象セッションを選択してください。')
        return
    participant, sid = session['participant_id'], session['session_id']
    st.write(f'被験者：{participant} ／ 測定日：{session["measurement_date"]}（サイドバーで変更）')
    st.caption('角度判定は同側の ASIS・PSIS の画像上の投影角に基づきます。MediaPipe の HIP だけでは解剖学的な骨盤角は測れません。')
    operations = ('基準写真の登録', 'N・A・P 校正', '比較画像の解析', '判定精度の検証・出力', 'ランニング動画との連携')
    op = st.radio('操作', operations, horizontal=True, key=f'nap_op_{sid}')
    try:
        if op == operations[0]:
            _baseline_register(root, session, model, f'nap_base_{sid}')
        candidates = {r['baseline_id']: r for r in list_baselines(root, participant) if r.get('nap')}
        if not candidates:
            if op != operations[0]:
                st.info('先にこのタブで基準写真を登録してください。従来の基準姿勢比較タブは引き続き利用できます。')
            return
        selected = st.selectbox('保存済みの基準姿勢', list(candidates), key=f'nap_baseline_{sid}',
                                format_func=lambda x: f'{candidates[x]["name"] or "普段の立位"} · {x[9:24]} · {x[-6:]}')
        baseline = candidates[selected]
        ref = baseline['nap']['reference']
        st.caption(f'登録画像 {len(baseline["samples"])} 枚 ／ マーカー角の有効画像 {ref["valid_count"]} 枚')
        if ref['valid_count'] < 2:
            st.warning('マーカー角を繰り返し測定した基準写真が不足しています。1枚では基準角の再現性を確認できず、校正境界の信頼性も限定的です。')
        else:
            st.caption(f'基準角の画像間の最大−最小：{ref["span_deg"]:.2f}°')
        key = f'nap_{sid}_{selected}'
        if op == operations[1]:
            _fit(root, session, baseline, model, f'{key}_cal')
        if op == operations[0]:
            return
        calibration = _calibration(root, participant, baseline, key)
        if op == operations[2]:
            images = load_baseline(root, participant, selected)['images']
            _compare_photo(root, session, baseline, images, calibration, model, f'{key}_cmp')
        elif op == operations[3]:
            _validation(root, session, baseline, calibration, f'{key}_validate')
        elif op == operations[4]:
            from .nap_video_tab import running_page
            running_page(root, session, baseline, calibration, model, stage, f'{key}_video')
    except ERRORS as error:
        st.error(f'N・A・P の処理を完了できません：{error}')
