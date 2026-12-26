"""Full-frame and tiled vehicle detection. Never needs a parking layout."""
from pathlib import Path
import cv2
import numpy as np
from models.yolo.onnx_detector import single_pass
from slots.occupancy_logic import iou


def read_image(path):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None or min(im.shape[:2]) < 32:
        raise ValueError("Choose a readable photo at least 32 pixels wide and high.")
    return im


def scan(frame, thorough=True):
    """Scan the entire scene even when there are no calibrated spaces."""
    h, w = frame.shape[:2]
    candidates = []

    def run(im, x=0, y=0, seam=False, flip=False):
        ih, iw = im.shape[:2]
        for l,t,r,b,p in single_pass(cv2.flip(im, 1) if flip else im):
            if flip:
                l, r = iw-r, iw-l
            if min(r-l, b-t) < 5 or max((r-l)/(b-t), (b-t)/(r-l)) > 5:
                continue
            if seam and ((x and l < 4) or (y and t < 4) or
                         (x+iw < w and r > iw-4) or (y+ih < h and b > ih-4)):
                continue
            candidates.append((x+l,y+t,x+r,y+b,p))

    run(frame)
    if thorough:
        # Boost shadow detail, and use a mirrored view for partial vehicles.
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(10,8)).apply(lab[:,:,0])
        run(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), flip=True)
        side = max(465, int(max(w,h)/4.2))
        def starts(length):
            if length <= side:
                return [0]
            count = int(np.ceil((length-side)/(.73*side)))+1
            return np.linspace(0, length-side, count, dtype=int).tolist()
        if max(w,h) > side:
            for y in starts(h):
                for x in starts(w):
                    run(frame[y:y+side, x:x+side], x, y, seam=True)
    # Keep one box per car and reject isolated weak detections.
    kept = []
    for a in sorted(candidates,key=lambda b:-b[4]):
        if a[4] < .28 and not any(a is not b and iou(a,b)>.48 for b in candidates):
            continue
        if any(iou(a,b)>.43 or nested(a,b) for b in kept):
            continue
        kept.append(a)
    return [list(b[:4])+[round(b[4],4)] for b in kept]


def nested(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter > .79 * min((r-l)*(d-t) for l,t,r,d,_ in (a,b))

