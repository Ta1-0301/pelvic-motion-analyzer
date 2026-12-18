"""Plotly and OpenCV share the same root-relative H36M geometry and view vectors."""
import cv2
import numpy as np
import plotly.graph_objects as go

from .data_export import csv_bytes, json_bytes
from .model_export import output
from .model_video import GOLD, MINT, WHITE, fit, encode, matched, replay, text
from .motion_job import JOINTS, validate

TITLE = 'AI-estimated 3D Pose'
MODEL = 'MotionBERT DSTFormer FT H36M'
AXES = 'H36M root-relative model units: X image right, Y depth away, Z up (raw x,z,-y)'
EDGES = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(9,10),
         (8,11),(11,12),(12,13),(8,14),(14,15),(15,16)]
VIEWS = {'正面': (0,-1,0), '側面': (1,0,0), '背面': (0,1,0), '斜め': (.8,-1,.35)}


def points(row):
    if row['xyz'] is None:
        return None
    return np.asarray(row['xyz'])[:,[0,2,1]] * [1,1,-1]


def radius(data):
    return 1.1 * max((np.linalg.norm(points(r), axis=1).max() for rows in data['trials'].values()
                      for r in rows if r['xyz'] is not None), default=1.) or 1.


def _trace(row, condition):
    pts = points(row)
    x,y,z = [[],[],[]] if pts is None else pts.T.tolist()
    lines = [[],[],[]]
    if pts is not None:
        for a,b in EDGES:
            for axis, values in enumerate(lines):
                values.extend([pts[a,axis], pts[b,axis], None])
    return [go.Scatter3d(x=lines[0],y=lines[1],z=lines[2], mode='lines', hoverinfo='skip',
                         line=dict(width=5,color='#58dcbc')),
            go.Scatter3d(x=x,y=y,z=z,text=JOINTS,mode='markers',marker=dict(size=4,color='#ffc658'),
                         name=condition, hovertemplate='%{text}<br>%{x}, %{y}, %{z}<extra></extra>')]


def figure(data, condition, index, view):
    rows = data['trials'][condition]
    r = radius(data)
    direction = np.array(VIEWS[view])
    eye = dict(zip('xyz', 1.8*direction/np.linalg.norm(direction)))
    scene = dict(aspectmode='cube', camera=dict(eye=eye,up=dict(x=0,y=0,z=1),projection=dict(type='orthographic')))
    for axis, title in zip('xyz', ('X right','Y depth','Z up')):
        scene[axis+'axis'] = dict(range=[-r,r],title=title,autorange=False)
    animation = []
    for i,row in enumerate(rows):
        label = f"{condition} · #{row['frame_id']} · {row['timestamp_ms']/1000:.3f} s"
        if row['xyz'] is None:
            label += ' · N/A'
        animation.append(go.Frame(name=str(i),data=_trace(row,condition),layout=go.Layout(title_text=label)))
    fig = go.Figure(data=animation[index].data, frames=animation)
    ms = 1000/data['plans'][condition]['fps']
    fig.update_layout(scene=scene, showlegend=False, height=560, title=animation[index].layout.title,
                      margin=dict(l=0,r=0,t=50,b=50), uirevision=view,
                      updatemenus=[dict(type='buttons',x=.5,y=0,xanchor='center',yanchor='top',direction='left',buttons=[
                          dict(label='再生',method='animate',args=[None,dict(frame=dict(duration=ms,redraw=True),transition=dict(duration=0),fromcurrent=True)]),
                          dict(label='停止',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])])
    return fig


def panel(row, condition, view, limit, width):
    canvas = np.full((720,width,3),(32,25,21),np.uint8)
    text(canvas, TITLE, (22,36), .71, MINT)
    text(canvas, f'{condition}  |  MotionBERT  |  H36M', (22,68), .58)
    text(canvas, f"#{row['frame_id']}   {row['timestamp_ms']/1000:.3f} s", (22,690), .65)
    xyz = points(row)
    if xyz is None:
        text(canvas, 'N/A', (width//2-36,360), .95, GOLD)
        return canvas
    eye = np.array(VIEWS[view],float)
    eye /= np.linalg.norm(eye)
    right = np.cross([0,0,1],eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye,right)
    scale = min(282,(width-24)/2)/limit
    xy = np.rint(xyz @ np.array([right,-up]).T * scale + [width/2,370]).astype(np.int32)
    for a,b in EDGES:
        color = GOLD if JOINTS[b].startswith('right') else MINT
        cv2.line(canvas,xy[a],xy[b],color,5,cv2.LINE_AA)
    for pt in xy:
        cv2.circle(canvas,pt,6,WHITE,-1,cv2.LINE_AA)
    return canvas


def movie(data, view, conditions, source=None):
    if len(conditions)>1:
        matched(data['plans'])
    limit = radius(data)
    width = 426 if len(conditions)==3 else 640 if source else 1280
    images = replay(source,data['plans'][conditions[0]]) if source else None
    try:
        for i in range(len(data['trials'][conditions[0]])):
            panes = [panel(data['trials'][c][i],c,view,limit,width) for c in conditions]
            if images is not None:
                panes.insert(0,fit(next(images),640,720))
            yield cv2.copyMakeBorder(np.hstack(panes),0,0,int(width==426),int(width==426),cv2.BORDER_CONSTANT)
    finally:
        if images is not None:
            images.close()


def export_3d(root, sid, data, view, paths=None):
    validate(data,data['plans'])
    meta = {k:v for k,v in data.items() if k!='trials'}
    release = 'MMPose '+data['packages']['mmpose']+' / '+data['models'][1][2][:12]
    meta.update(view=view, model_name=MODEL, model_version=release, coordinate_system=AXES,
                edges=EDGES, scale_radius=radius(data), video=bool(paths), filter='none')
    files = []
    with output(root,sid,'motionbert',meta) as (folder,dest):
        for c,rows in data['trials'].items():
            target = folder/c
            target.mkdir()
            (target/'worker_frames.json').write_bytes(json_bytes({'frames':rows}))
            output_rows = []
            for row in rows:
                xyz = points(row)
                for i,name in enumerate(JOINTS):
                    x,y,z = xyz[i] if xyz is not None else (None,None,None)
                    output_rows.append(dict(session_id=sid,condition=c,frame_id=row['frame_id'],timestamp_ms=row['timestamp_ms'],
                        model_name=MODEL,model_version=release,joint_name=name,x=x,y=y,z=z,coordinate_system=AXES,valid=xyz is not None))
            (target/'keypoints_3d.csv').write_bytes(csv_bytes(output_rows))
            if paths:
                for name,source in [('skeleton_3d.mp4',None),('comparison_3d.mp4',paths[c])]:
                    encode(target/name,data['plans'][c]['fps'],movie(data,view,c,source))
                    files.append(dest/c/name)
        if paths and len(data['trials'])==3:
            encode(folder/'nap_motionbert.mp4',data['plans']['N']['fps'],movie(data,view,'NAP'))
            files.append(dest/'nap_motionbert.mp4')
    return dest,files
