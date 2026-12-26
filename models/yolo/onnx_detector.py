from pathlib import Path
import cv2,numpy as np
from functools import lru_cache
from preprocessing.steps import letterbox
@lru_cache(1)
def load():
    return cv2.dnn.readNetFromONNX(str(Path(__file__).with_name("yolov8n.onnx")))
def single_pass(frame):
    im,s,(dx,dy)=letterbox(frame,640)
    net=load()
    net.setInput(cv2.dnn.blobFromImage(im,1/255.,swapRB=True))
    raw=net.forward()[0].T
    probs=raw[:,4:]
    scores=probs.max(axis=1)
    ok=np.isin(probs.argmax(axis=1),[2,5,7]) & (scores>=.15)
    boxes=raw[ok,:4].copy()
    if not len(boxes):return []
    boxes[:,:2]-=boxes[:,2:]/2
    scores=scores[ok]
    keep=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.15,.7)
    out=[]
    for i in np.asarray(keep,dtype=int).flatten():
        x,y,w,h=boxes[i]
        out.append((max(0,round((x-dx)/s)),max(0,round((y-dy)/s)),min(frame.shape[1],round((x+w-dx)/s)),min(frame.shape[0],round((y+h-dy)/s)),float(scores[i])))
    return out


def detect(frame):
    h,w=frame.shape[:2]
    if w<900 or h>540:return single_pass(frame)
    combined=[]
    for x0 in np.linspace(0,w-480,3,dtype=int):
        for a,b,c,d,score in single_pass(frame[:,x0:x0+480]):
            if (a<3 and x0>0) or (c>477 and x0+480<w):continue
            combined.append((int(a+x0),b,int(c+x0),d,score))
    if not combined:return []
    keep=cv2.dnn.NMSBoxes([[a,b,c-a,d-b] for a,b,c,d,_ in combined],[r[4] for r in combined],.15,.5)
    return [combined[i] for i in np.asarray(keep,dtype=int).flatten()]


def detect_extended(frame, slots):
    """Use overlapping tiles at the PUCPR scale, with more zoom at the far end."""
    from slots.occupancy_logic import slot_box
    height, width = frame.shape[:2]
    areas = [slot_box(s) for s in slots]
    candidates = []
    for top, bottom, size, count in [(0, 272, 352, 5), (154, 536, 448, 4), (389, 720, 512, 3)]:
        for left in np.linspace(0, width - size, count, dtype=int).tolist():
            right = left + size
            if not any(left <= x1 and x2 < right and top <= y1 and y2 < bottom
                       for x1, y1, x2, y2 in areas):
                continue
            for x1, y1, x2, y2, score in single_pass(frame[top:bottom, left:right]):
                # Another tile contains the complete car across a seam.
                if (left > 0 and x1 < 3) or (right < width and x2 > size - 3):
                    continue
                if (top > 0 and y1 < 3) or (bottom < height and y2 > bottom - top - 3):
                    continue
                candidates.append((left+x1, top+y1, left+x2, top+y2, score))
    if not candidates:
        return []
    keep = cv2.dnn.NMSBoxes([[a,b,c-a,d-b] for a,b,c,d,_ in candidates],
                            [r[4] for r in candidates], .15, .5)
    return [candidates[i] for i in np.asarray(keep, dtype=int).flatten()]
