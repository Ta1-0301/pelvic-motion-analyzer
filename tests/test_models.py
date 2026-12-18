"""Synthetic geometry, frame correspondence, missingness and real H.264 container checks."""
import csv
import json
import math

import cv2
import numpy as np
import pytest

from src import model_analysis as analysis
from src.data_export import create_session
from src.model_engines import MP, RT, MAP, COMMON, adapt, RTMPoseEngine
from src.model_export import export_2d
from src.model_replay import rerender, runs
from src.model_video import Display, matched, encode
from src.motion_job import MotionJob, JOINTS, validate
from src.motion_view import figure, export_3d, points, movie, VIEWS
from src.motion_worker import windows


def make_pose(name, fid=0, stamp=0., mirrored=False, score=.8):
    image = np.zeros((100,200,3),np.uint8)
    values = {'left_shoulder':(90,10),'left_hip':(70,30),'left_knee':(70,60),
              'left_ankle':(40,60),'right_hip':(80,36)}
    raw = []
    for i in range(33 if name==MP else 26):
        joint = next((k for k,v in MAP[name].items() if i==v),None)
        x,y = values.get(joint,(5,10))
        if mirrored:
            x = 199-x
        raw.append(dict(x=x/200,y=y/100,visibility=1.,presence=score) if name==MP else dict(x=x,y=y,score=score))
    return adapt(name,'test',image,fid,stamp,1.5,raw,.5,mirrored)


@pytest.mark.parametrize('name,first,heel',[(MP,11,29),(RT,5,24)])
def test_joint_order_and_geometry(name,first,heel):
    for i,part in enumerate(('shoulder','elbow','wrist','hip','knee','ankle','heel')):
        for side,n in [('left',0),('right',1)]:
            expected = (heel if part=='heel' else first+2*i+(6 if name==MP and i>=3 else 0))+n
            assert MAP[name][side+'_'+part]==expected
    assert not any('toe' in k or 'index' in k for k in COMMON)
    pose=make_pose(name)
    assert pose.point('left_foot_index' if name==RT else 'left_big_toe') is None
    assert pose.point('left_ankle')==pytest.approx((40,60))
    assert make_pose(name,mirrored=True).point('left_hip')==pytest.approx((70,30))
    row=analysis.metrics(pose,'left','right')
    assert row['trunk_deg']==pytest.approx(45)
    assert row['hip_deg']==pytest.approx(135)
    assert row['knee_deg']==pytest.approx(90)
    assert row['hip_ankle_ratio']==pytest.approx(.5)
    assert row['hip_mid_height_px']==pytest.approx(67)
    assert analysis.metrics(pose,'left','left')['trunk_deg']==pytest.approx(-45)
    assert analysis.metrics(pose,'left','right',baseline=row)['hip_delta_pct']==0
    with pytest.raises(ValueError):
        analysis.metrics(pose,'left','right',baseline=row|{'model_name':'other'})
    assert analysis.metrics(make_pose(name,score=.1),'left','right')['hip_deg'] is None
    assert not make_pose(name,score=math.nan).valid


def test_missing_and_cuda(monkeypatch):
    monkeypatch.setattr('src.model_engines.cuda_status',lambda:(False,'cpu'))
    with pytest.raises(RuntimeError,match='CPU'):
        RTMPoseEngine(device='cuda')
    engine=object.__new__(RTMPoseEngine)
    engine.body=type('NoRunner',(),{'det_model':lambda self,x: []})()
    assert engine._infer(None,0,False)==([], 'no_person')
    with pytest.raises(ValueError):
        encode('unused',float('nan'),iter([]))


@pytest.fixture
def videos(tmp_path):
    paths={}
    for j,c in enumerate('NAP'):
        p=tmp_path/(c+'.mp4')
        writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),10,(200,100))
        assert writer.isOpened()
        for i in range(5):
            writer.write(np.full((100,200,3), 30*j+i*5,np.uint8))
        writer.release()
        paths[c]=p
    return paths


def assert_movie(p):
    video=cv2.VideoCapture(str(p))
    assert int(video.get(cv2.CAP_PROP_FOURCC)).to_bytes(4,'little').lower() in (b'avc1',b'h264')
    assert video.get(cv2.CAP_PROP_FPS)==pytest.approx(10)
    assert video.get(cv2.CAP_PROP_FRAME_COUNT)==3
    for _ in range(3):
        assert video.read()[0]
    assert not video.read()[0]
    video.release()


class Synthetic:
    name=MP
    def __init__(self,*args):
        self.calls=[]
    def estimate_frame(self,image,fid,stamp):
        self.calls.append((fid,stamp,float(image.mean())))
        return make_pose(self.name,fid,stamp,score=.1 if fid==2 else .8)
    def estimate_image(self,image):
        return make_pose(self.name,-1)
    def get_model_info(self):
        return {'calls':self.calls}
    def close(self):
        pass


class SyntheticRT(Synthetic):
    name=RT


def plans_for(videos):
    return {c:analysis.clip_plan(p,(.1,.4)) for c,p in videos.items()}


def test_pair_and_videos(videos,monkeypatch,tmp_path):
    monkeypatch.setattr(analysis,'MediaPipeEngine',Synthetic)
    monkeypatch.setattr(analysis,'RTMPoseEngine',SyntheticRT)
    settings=dict(side='left',facing='right',threshold=.5,mirrored=False,mode='balanced',device='cpu')
    plans=plans_for(videos)
    matched(plans)
    with pytest.raises(ValueError):
        matched(plans|{'P':plans['P']|{'fps':20}})
    trials={c:analysis.analyze(p,plans[c],settings,[MP,RT],True) for c,p in videos.items()}
    t=trials['N']
    assert t.models[MP]==t.models[RT] and len(t.models[MP]['calls'])==3
    assert [r['frame_id'] for r in t.rows[MP]]==[1,2,3]
    assert [r['timestamp_ms'] for r in t.rows[RT]]==pytest.approx([100,200,300])
    assert list(analysis.summary(t))[0]['missing_frames']==1
    assert all(r['disagreement_px']==pytest.approx(0) for r in analysis.coordinates(t,0))
    labels={(0,'left_hip'):(73,34),(1,'left_hip'):(70,30)}
    errors,avg=analysis.evaluate(t,labels)
    assert errors[0]['pixel_error']==5 and errors[1]['pixel_error'] is None
    assert avg[0]['mean_normalized_error']==pytest.approx(5/math.hypot(200,100))
    assert avg[1]['missing_detection_rate']==.5
    sid=create_session(tmp_path,'QA','demo',{})['session_id']
    dest,files=export_2d(tmp_path,sid,trials,{'N':labels},Display(),videos)
    assert len(files)==14
    for path in files:
        assert_movie(path)
    assert len(t.models[MP]['calls'])==3
    with (dest/'N/rtmpose/metrics.csv').open(encoding='utf-8-sig') as src:
        rows=list(csv.DictReader(src)); assert rows[1]['hip_deg']==''
    assert analysis.paired_summary(t)[0]['paired_frames']==2
    assert analysis.paired_summary(t)[0]['mean_absolute_difference']==0
    assert analysis.condition_summary(trials)[2]['hip_shift_vs_N_pct']==0
    assert not list(runs(tmp_path,sid,[MP],videos))
    with pytest.raises(ValueError,match='元ファイル'):
        rerender(tmp_path,sid,dest.name,videos|{'N':videos['P']},[MP,RT],Display())
    replay,rendered=rerender(tmp_path,sid,dest.name,videos,[MP,RT],Display(panel=False))
    assert replay != dest and len(rendered)==11 and len(t.models[MP]['calls'])==3
    assert_movie(rendered[0])
    t.poses[RT][0].timestamp_ms+=1
    with pytest.raises(ValueError):
        list(analysis.coordinates(t,0))


def test_vfr_two_models_keep_pts_and_render_same_samples(videos, monkeypatch, tmp_path):
    from src import video_processor, model_video

    path = videos['N']
    times = [0., .04, .06, .30, .40]
    monkeypatch.setattr(video_processor, '_scan_timestamps',
                        lambda *_: (times, ['Variable frame rate (VFR) detected']))
    with pytest.raises(ValueError, match='CFR'):
        analysis.clip_plan(path, (0., .5), require_constant_rate=True)
    plan = analysis.clip_plan(path, (0., .5))
    assert plan['frames'] == list(enumerate(times))
    assert plan['playback_indices'] == [0, 2, 3, 3, 4]
    assert plan['time_basis'] == 'relative PTS'
    monkeypatch.setattr(analysis, 'MediaPipeEngine', Synthetic)
    monkeypatch.setattr(analysis, 'RTMPoseEngine', SyntheticRT)
    settings = dict(side='left', facing='right', threshold=.5, mirrored=False, mode='balanced', device='cpu')
    trial = analysis.analyze(path, plan, settings, [MP, RT])
    assert trial.models[MP] == trial.models[RT]
    assert [r['timestamp_ms'] for r in trial.rows[RT]] == pytest.approx([0, 40, 60, 300, 400])
    for i, image in model_video._playback(path, plan):
        assert image.mean() == trial.models[RT]['calls'][i][2]
    sid = create_session(tmp_path, 'QA', 'demo', {})['session_id']
    dest, files = export_2d(tmp_path, sid, {'N': trial}, {}, Display(), {'N': path})
    with (dest/'N/rtmpose/metrics.csv').open(encoding='utf-8-sig') as src:
        assert [float(r['timestamp_ms']) for r in csv.DictReader(src)] == pytest.approx([0, 40, 60, 300, 400])
    _, movies = rerender(tmp_path, sid, dest.name, {'N': path}, [MP, RT], Display())
    assert len(files) == 4 and len(movies) == 3
    for movie_path in files + movies:
        cap = cv2.VideoCapture(str(movie_path))
        try:
            levels = [cap.read()[1][180:220, 170:200].mean() for _ in range(5)]
            assert levels[2] == pytest.approx(levels[3], abs=1)
            assert not cap.read()[0]
        finally:
            cap.release()


def test_clip_plan_drift_and_strict_mode(videos, monkeypatch):
    from src import video_processor

    monkeypatch.setattr(video_processor, '_scan_timestamps', lambda *_: ([0, .1, .2, .32, .4], []))
    assert 'playback_indices' in analysis.clip_plan(videos['N'], (.1, .5))
    with pytest.raises(ValueError, match='CFR'):
        analysis.clip_plan(videos['N'], (.1, .5), require_constant_rate=True)


def test_motion_export_and_gaps(videos,tmp_path):
    assert list(windows([True]*245+[None,True]))==[(0,243),(243,245),(246,247)]
    plans=plans_for(videos)
    trials={c:[dict(frame_id=fid,timestamp_ms=t*1000,xyz=[[1,2,3]]*17 if fid!=2 else None)
               for fid,t in p['frames']] for c,p in plans.items()}
    data=dict(trials=trials,plans=plans,joints=JOINTS,models=[[],['','','test']],packages={'mmpose':'synthetic'})
    assert np.array_equal(points(trials['N'][0])[0],[1,3,-2])
    for view in VIEWS:
        fig=figure(data,'N',0,view)
        assert len(fig.frames)==3 and not fig.frames[1].data[0].x
        assert fig.layout.scene.aspectmode=='cube'
    assert next(movie(data,'側面','NAP')).shape==(720,1280,3)
    sid=create_session(tmp_path,'QA','demo',{})['session_id']
    dest,files=export_3d(tmp_path,sid,data,'斜め',videos)
    assert len(files)==7
    for p in files:
        assert_movie(p)
    with (dest/'N/keypoints_3d.csv').open(encoding='utf-8-sig') as src:
        rows=list(csv.DictReader(src)); assert len(rows)==51 and rows[17]['x']=='' and rows[0]['session_id']==sid
    assert json.loads((dest/'metadata.json').read_text(encoding='utf-8'))['view']=='斜め'
    trials['A'][0]['frame_id']=20
    with pytest.raises(ValueError):
        validate(data,plans)


def test_missing_all_frames(monkeypatch, tmp_path, videos):
    class Empty(SyntheticRT):
        def estimate_frame(self,image,fid,stamp):
            return adapt(RT,'test',image,fid,stamp,1,[],.5,error='no_person')
    monkeypatch.setattr(analysis,'RTMPoseEngine',Empty)
    settings=dict(side='left',facing='right',threshold=.5,mirrored=False,mode='balanced',device='cpu')
    t=analysis.analyze(videos['N'],plans_for(videos)['N'],settings,[RT])
    sid=create_session(tmp_path,'QA','demo',{})['session_id']
    dest,_=export_2d(tmp_path,sid,{'N':t},{},Display())
    assert list(analysis.summary(t))[0]['missing_rate']==1
    assert (dest/'N/rtmpose/landmarks.csv').read_text(encoding='utf-8-sig').startswith('frame_id,')
    _,files=rerender(tmp_path,sid,dest.name,{'N':videos['N']},[RT],Display())
    assert_movie(files[0])


def test_download_failure_and_checksum(tmp_path,monkeypatch):
    from src import motion_worker
    monkeypatch.setattr(motion_worker,'ROOT',tmp_path)
    def offline(*args,**kwargs):
        raise OSError('offline')
    monkeypatch.setattr(motion_worker,'urlopen',offline)
    with pytest.raises(OSError,match='offline'):
        motion_worker.weight('demo.pth','invalid')
    path=tmp_path/'models/motionbert/demo.pth'
    assert not path.exists()
    path.write_bytes(b'not a checkpoint')
    with pytest.raises(ValueError,match='Invalid checkpoint'):
        motion_worker.weight('demo.pth','invalid')


def test_model_switch(tmp_path,monkeypatch,videos):
    from streamlit.testing.v1 import AppTest
    import app
    monkeypatch.setattr(app,'OUTPUT',tmp_path)
    monkeypatch.setattr(analysis,'RTMPoseEngine',SyntheticRT)
    create_session(tmp_path,'QA','demo',{})
    at=AppTest.from_string('import app; app.main()',default_timeout=30)
    at.session_state['workspace_tab']='動画と測定'
    at.run()
    def widget(widgets,label):
        return next(w for w in widgets if w.label==label)
    assert widget(at.selectbox,'姿勢推定モデル').value==MP
    widget(at.selectbox,'姿勢推定モデル').select(RT).run()
    assert widget(at.selectbox,'RTMPoseモデル').value=='balanced'
    widget(at.file_uploader,'N 解析用動画 (MP4 / MOV)').set_value(('N.mp4',videos['N'].read_bytes(),'video/mp4')).run()
    widget(at.number_input,'区間長 (s)').set_value(.3).run()
    widget(at.button,'2D 推論実行').click().run()
    assert not at.exception and not at.error
    assert any(w.value=='精度未検証' for w in at.info)
    widget(at.selectbox,'RTMPoseモデル').select('performance').run()
    assert not any(w.label=='モデル別 CSV・設定を保存' for w in at.button)
    widget(at.selectbox,'姿勢推定モデル').select(MP).run()
    assert not at.exception and not any(w.label=='RTMPoseモデル' for w in at.selectbox)


def test_missing_worker_does_not_break_2d(monkeypatch,tmp_path):
    monkeypatch.setenv('PELVI_3D_PYTHON',str(tmp_path/'absent'))
    job=MotionJob('a',{},(0,1),'cpu',False,None)
    job.thread.join(5)
    assert job.error and job.result is None
    assert analysis.metrics(make_pose(MP),'left','right')['knee_deg']==90
