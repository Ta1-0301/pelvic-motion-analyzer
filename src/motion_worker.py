"""Isolated Python 3.10 entry point. Only load pinned official checkpoints, never uploaded weights."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://download.openmmlab.com/mmpose/v1/'
MODELS = (
    ('body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_aic-coco-256x192.py',
     'projects/rtmposev1/rtmpose-s_simcc-coco_pt-aic-coco_420e-256x192-8edcf0d7_20230127.pth',
     '29dcacbb5c5f3ab2f03a67fedcb58cf7287f93b9a8a9d893f42416b63fc304ba'),
    ('body_3d_keypoint/motionbert/h36m/motionbert_dstformer-ft-243frm_8xb32-120e_h36m.py',
     'body_3d_keypoint/pose_lift/h36m/motionbert_ft_h36m-d80af323_20230531.pth',
     'd80af32396c60cf66fa5afb7ef7f7c869ae0851afd3d91a75d55e76c5a62cb23'))


def checksum(path):
    sha = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            sha.update(block)
    return sha.hexdigest()


def weight(url, expected):
    path = ROOT / 'models' / 'motionbert' / Path(url).name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            with urlopen(BASE+url, timeout=60) as response, tmp.open('xb') as out:
                for block in iter(lambda: response.read(1024*1024), b''):
                    out.write(block)
            if checksum(tmp) != expected:
                raise ValueError('Checkpoint download SHA256 mismatch: '+path.name)
            if not path.exists():
                tmp.rename(path)
    if checksum(path) != expected:
        raise ValueError('Invalid checkpoint: '+path.name)
    return str(path)


def windows(samples):
    start = 0
    while start < len(samples):
        if not samples[start]:
            start += 1
            continue
        end = start+1
        while end < len(samples) and end-start < 243 and samples[end]:
            end += 1
        yield start, end
        start = end


def run(folder):
    import cv2
    import numpy as np
    import torch
    import mmpose
    from mmpose.apis import init_model, inference_topdown, convert_keypoint_definition
    from mmengine.dataset import Compose, pseudo_collate

    def report(text):
        print(text, flush=True)

    job = json.loads((folder/'request.json').read_text(encoding='utf-8'))
    device = job['device']
    torch.set_num_threads(4)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA unavailable; select CPU')
    configs = Path(mmpose.__file__).parent/'.mim'/'configs'
    report('Load COCO17 + MotionBERT')
    pose, lifter = [init_model(str(configs/cfg), weight(url, sha), device=device) for cfg, url, sha in MODELS]
    pipeline = Compose(lifter.cfg.test_dataloader.dataset.pipeline)
    names = [lifter.dataset_meta['keypoint_id2name'][i] for i in range(17)]
    if pose.dataset_meta['dataset_name'] != 'coco' or lifter.dataset_meta['dataset_name'] != 'h36m':
        raise ValueError('Unexpected MMPose dataset definitions')
    data = dict(joints=names, models=MODELS, device=device, packages={p: version(p) for p in
                ('mmpose','mmcv','mmdet','mmengine','torch','torchvision','opencv-python','numpy')},
                gate='COCO17: both hips + >=8 in frame scores >=0.30; no temporal gap filling',
                input='single person, full image; convert_keypoint_definition coco to h36m; MotionBERTLabel w,h; windows <=243',
                trials={})
    for c, plan in job['plans'].items():
        path = folder/(c+'.mp4')
        if checksum(path) != plan['video_sha256']:
            raise ValueError('Video identity mismatch')
        w, h = plan['width'], plan['height']
        frames = dict(plan['frames'])
        samples, records = [], []
        reader = cv2.VideoCapture(str(path))
        try:
            for fid in range(max(frames)+1):
                if not reader.grab():
                    raise ValueError('Video decode failed at frame '+str(fid))
                if fid not in frames:
                    continue
                ok, image = reader.retrieve()
                if not ok or image.shape[:2] != (h,w):
                    raise ValueError('Video dimension or decode mismatch')
                result = inference_topdown(pose, cv2.flip(image,1) if job['mirrored'] else image)
                row = dict(frame_id=fid, timestamp_ms=frames[fid]*1000, xyz=None, coco=None)
                records.append(row)
                samples.append(None)
                if len(records)%5 == 1:
                    report(f'{c} COCO17 {len(records)}/{len(frames)}')
                if len(result) != 1:
                    continue
                pred = result[0].pred_instances
                pts, scores = pred.keypoints, pred.keypoint_scores
                if pts.shape != (1,17,2) or scores.shape != (1,17):
                    raise ValueError('Expected one COCO17 sample')
                if not (np.isfinite(pts).all() and np.isfinite(scores).all()):
                    continue
                row['coco'] = np.column_stack([pts[0], scores[0]]).tolist()
                good = (scores[0] >= .3) & ((pts[0] >= 0) & (pts[0] < [w,h])).all(axis=1)
                if not good[11:13].all() or good.sum() < 8:
                    continue
                samples[-1] = convert_keypoint_definition(pts, 'coco', 'h36m').tolist()
        finally:
            reader.release()
        for start, end in windows(samples):
            report(f'{c} MotionBERT {start+1}-{end}/{len(samples)}')
            # MMPose 1.3.2 inference_pose_lifter_model hardcodes a one-frame
            # dummy target; MotionBERTLabel needs T targets when T > 1.
            # Use the official configured test pipeline/codec and test_step.
            n = end-start
            sample = dict(lifter.dataset_meta, keypoints=np.asarray(samples[start:end],np.float32)[:,0],
                          keypoints_visible=np.ones((n,17),np.float32), camera_param=dict(w=w,h=h),
                          lifting_target=np.zeros((n,17,3),np.float32), factor=np.zeros(n,np.float32),
                          lifting_target_visible=np.ones((n,17,1),np.float32))
            with torch.no_grad():
                lifted = lifter.test_step(pseudo_collate([pipeline(sample)]))
            if not lifted:
                continue
            xyz = lifted[0].pred_instances.keypoints
            if xyz.shape == (1,end-start,17,3):
                xyz = xyz[0]
            if xyz.shape != (end-start,17,3):
                raise ValueError(f'Unexpected MotionBERT output {xyz.shape}, expected {end-start} frames')
            for i, points in enumerate(xyz, start):
                if np.isfinite(points).all():
                    records[i]['xyz'] = points.tolist()
        data['trials'][c] = records
    (folder/'result.json').write_text(json.dumps(data,allow_nan=False), encoding='utf-8')
    report('Complete')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
