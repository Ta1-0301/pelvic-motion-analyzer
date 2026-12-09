"""Independent COM and hip trajectories with visible missing-data gaps."""
import cv2
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visualizer import CONNECTIONS

from .center_of_mass import projected_landmarks
from .vertical_oscillation import valid_runs

COM_COLOR, HIP_COLOR = '#00bfd5', '#e69818'


def _px(x, y):
    return round(x), round(y)


def overlay(image, result, index):
    out = image.copy()
    row = result.trajectory[index]
    points, _ = projected_landmarks(result.poses[index], result.confidence)
    for a, b in CONNECTIONS:
        if a in points and b in points:
            cv2.line(out, _px(*points[a]), _px(*points[b]), (195, 195, 195), 2, cv2.LINE_AA)
    history = [r for r in result.trajectory[max(0, index - 119):index + 1] if row['timestamp_ms'] - r['timestamp_ms'] <= 1200]
    path = [None if r['estimated_com_y'] is None else _px(r['estimated_com_x'], r['estimated_com_y']) for r in history]
    times = [r['timestamp_ms'] for r in history]
    for a, b in valid_runs(path, times):
        for p1, p2 in zip(path[a:b], path[a+1:b]):
            cv2.line(out, p1, p2, (215, 191, 0), 2, cv2.LINE_AA)
    for x, y, color, name in ((row['hip_midpoint_x'], row['hip_midpoint_y'], (24, 152, 230), 'Hip Midpoint'),
                              (row['estimated_com_x'], row['estimated_com_y'], (215, 191, 0), 'Estimated COM')):
        if x is not None:
            cv2.circle(out, _px(x, y), 6, color, -1, cv2.LINE_AA)
            cv2.putText(out, name, _px(min(x + 9, max(0, out.shape[1] - 135)), y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, .47, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, name, _px(min(x + 9, max(0, out.shape[1] - 135)), y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
    return out


def trace_figure(result, boundaries, *, processed, cursor_s):
    rows = result.trajectory
    times = [r['timestamp_ms'] / 1000 for r in rows]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72, .28], vertical_spacing=.12)
    for title, field, color, panel in (
        ('Estimated Whole-Body COM', 'filtered_com_height' if processed else 'estimated_com_height', COM_COLOR, 1),
        ('Hip Midpoint', 'filtered_hip_height' if processed else 'hip_midpoint_height', HIP_COLOR, 1),
        ('手前側足首の前後変位（画面高比）', 'gait_signal', '#8690af', 2),
    ):
        values = [r[field] for r in rows]
        x, y = [], []
        for a, b in valid_runs(values, times):
            x.extend([*times[a:b], None])
            y.extend([*values[a:b], None])
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines+markers', marker=dict(size=2), name=title, line=dict(color=color),
                                 connectgaps=False), row=panel, col=1)
    ids = {r['frame_id']: r for r in rows}
    active = [ids[i] for i in boundaries]
    if active:
        for boundary in active:
            fig.add_vline(x=boundary['timestamp_ms']/1000, line_width=1, line_color='rgba(140,150,160,.3)')
        fig.add_trace(go.Scatter(x=[r['timestamp_ms']/1000 for r in active], y=[r['gait_signal'] for r in active],
                                 mode='markers', marker=dict(symbol='diamond', size=8), name='使用する周期境界',
                                 text=[f"frame {r['frame_id']}" for r in active]), row=2, col=1)
    fig.add_vline(x=cursor_s, line_dash='dot', line_color='gray')
    fig.update_yaxes(title_text=f"高さ ({rows[0]['height_unit']})", row=1, col=1)
    fig.update_yaxes(title_text='画面高比', row=2, col=1)
    fig.update_xaxes(title_text='動画内時刻 (s)', row=2, col=1)
    fig.update_layout(height=475, margin=dict(t=18, b=10, l=30, r=25), legend=dict(orientation='h'))
    return fig


def cycle_figure(cycles, field, unit, title):
    fig = go.Figure()
    for label, records in cycles.items():
        values = [r[field] for r in records if r[field] is not None]
        if values:
            fig.add_trace(go.Box(y=values, name=label, boxpoints='all'))
    fig.update_layout(height=300, title=title, yaxis_title=unit, margin=dict(t=55, b=15, l=30, r=20))
    return fig if fig.data else None
