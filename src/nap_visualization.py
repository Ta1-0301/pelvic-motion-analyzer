"""Draw the original image geometry (do not stretch or infer marker points)."""
import cv2

from visualizer import CONNECTIONS
from .reference_analysis import SIDE_IDS


def annotated_photo(image, sample, placement=None):
    height, width = image.shape[:2]
    scale = min(1, 960 / max(height, width))
    view = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    h, w = view.shape[:2]

    def pixel(x, y):
        return min(w - 1, max(0, round(x * w / width))), min(h - 1, max(0, round(y * h / height)))

    joints = {r['landmark_id']: pixel(r['x_px'], r['y_px']) for r in sample['landmarks'] if r['valid']}
    gold, white, green = (255, 197, 56), (240, 240, 240), (79, 232, 170)
    for a, b in CONNECTIONS:
        if a in joints and b in joints:
            cv2.line(view, joints[a], joints[b], gold, 2, cv2.LINE_AA)
    for i, point in joints.items():
        cv2.circle(view, point, 5 if i in (11, 12, 23, 24) else 2, gold, -1, cv2.LINE_AA)
    hip = joints.get(SIDE_IDS[sample['side']][1])
    if hip is not None:
        cv2.line(view, hip, (hip[0], max(0, hip[1] - h // 4)), white, 1, cv2.LINE_AA)
    marks = (placement or {}).get('markers')
    if marks:
        a, p = (pixel(*marks[tag]) for tag in ('asis', 'psis'))
        cv2.line(view, p, (a[0], p[1]), white, 1, cv2.LINE_AA)
        cv2.line(view, a, p, green, 2, cv2.LINE_AA)
        for name, point in (('ASIS', a), ('PSIS', p)):
            cv2.circle(view, point, 4, green, -1, cv2.LINE_AA)
            origin = max(0, min(w - 38, point[0] + 6)), max(13, point[1] - 7)
            cv2.putText(view, name, origin, cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(view, name, origin, cv2.FONT_HERSHEY_SIMPLEX, .42, green, 1, cv2.LINE_AA)
    return view
