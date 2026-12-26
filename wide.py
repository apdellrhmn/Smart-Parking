"""Parking inference and whole-frame vehicle detection, with no test labels as inputs."""
import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import cv2
import numpy as np
from scan import read_image, scan
from slots.occupancy_logic import slot_box, crop_slot, iou

ROOT = Path(__file__).resolve().parent
LAYOUTS = ROOT / "slots/wide"
PHOTOS = ROOT / "data"
KEYS = ["pucpr", "ufpr04", "ufpr05", "pucpr_crop", "ufpr04_crop", "ufpr05_crop"]
COLORS = {"free": (82,209,17), "busy": (35,42,242), "review": (0,182,255),
          "vehicle": (250,205,12), "curb": (225,103,203)}


def samples():
    return (
        sorted((PHOTOS/"own_samples").glob("*.jpg")) + sorted((PHOTOS/"gallery").glob("*.jpg")))


def sample_key(path):
    path = Path(path).resolve()
    if path.parent not in (PHOTOS/"own_samples", PHOTOS/"gallery"):
        return None
    return path.name.split("_")[0] + ("_crop" if path.parent.name == "gallery" else "")


@lru_cache(6)
def layout(key):
    if key not in KEYS:
        raise ValueError("Unknown map")
    return json.loads((LAYOUTS/(key+".json")).read_text())


def validate(table, frame):
    h,w = frame.shape[:2]
    if list(table["image_size"]) != [w,h]:
        raise ValueError("The map does not match the image dimensions.")
    if len({s["id"] for s in table["slots"]}) != len(table["slots"]):
        raise ValueError("Repeated slot ID")
    for s in table["slots"] + table.get("curbs", []):
        p = np.float32(s["polygon"])
        if p.shape != (4,2) or not cv2.isContourConvex(p) or not np.all((p>=0) & (p<[w,h])):
            raise ValueError("Invalid space boundary")
    return table


def probabilities(im, spaces):
    """Use the team's original preprocessing and evaluate the classifiers in batches."""
    if not spaces:
        return []
    from models.classification import predict_small, predict_mobile32
    import torch
    with torch.inference_mode():
        x = np.stack([predict_small.small_input(crop_slot(im,s)) for s in spaces])
        batches = torch.from_numpy(x).permute(0,3,1,2).split(128)
        def run(m):
            return torch.cat([m(b).softmax(dim=1)[:,1] for b in batches]).numpy()
        cnn, mobile = run(predict_small.load()), run(predict_mobile32.load())
    return [tuple(map(float,a)) for a in zip(cnn,mobile)]


def match(spaces, boxes):
    # One-to-one assignment prevents one car from occupying two adjacent spaces.
    pairs = []
    for i,s in enumerate(spaces):
        a,b,c,d = rect = slot_box(s)
        for j,box in enumerate(boxes):
            u,v,r,t,p = box
            if r<=a or t<=b or u>=c or v>=d:
                continue
            overlap = iou(rect,box)
            dx,dy = abs(u+r-a-c)/(2*(c-a)), abs(v+t-b-d)/(2*(d-b))
            if (overlap >= .24 and dx<.52 and dy<.55) or (
                    overlap >= .16 and dx<.36 and v<b and b+(d-b)*.23<=t<=d):
                pairs.append((overlap+.13*p-.15*(dx+dy),i,j,overlap))
    matches, used = {},set()
    for _,i,j,overlap in sorted(pairs,reverse=True):
        if i not in matches and j not in used:
            matches[i] = (j,overlap)
            used.add(j)
    return matches


def assess(im, table, boxes=None):
    validate(table,im)
    if boxes is None:
        boxes = scan(im)
    # Skip fragments far smaller than a local bay and detections centred on
    # fixed non-parking structures (e.g. the PUCPR planted traffic island).
    regions = table.get("obstacles", [])
    min_area = table.get("min_area",0)
    boxes = [b for b in boxes if (b[2]-b[0])*(b[3]-b[1]) >= min_area and not any(
        cv2.pointPolygonTest(np.float32(poly),((b[0]+b[2])/2,(b[1]+b[3])/2),False)>=0
        for poly in regions)]
    spaces = table["slots"]
    curb = table.get("curbs",[])
    all_areas = spaces + curb
    probs = probabilities(im, all_areas)
    matches = match(all_areas, boxes)
    rows, used, proposals = [],set(),[]
    for i,(slot,(pc,pm)) in enumerate(zip(all_areas,probs)):
        score = .62*pc + .38*pm
        j,ov = matches.get(i,(None,0))
        detected = j is not None and (ov>=.36 and boxes[j][4]>=.25 or
                                      ov>=.28 and boxes[j][4]>=.53 or
                                      ov>=.16 and boxes[j][4]>=.38 and slot.get("zone","").startswith("Upper"))
        if i>=len(spaces):
            if j is None and score>=.62:
                proposals.append(slot["polygon"])
            continue
        if detected:
            status = "busy"
        elif slot.get("occluded"):
            status = "busy" if score>=.90 and (j is not None or slot.get("zone") in ("West and centre", "East edge", "Canopy")) else "review"
        elif score>=.64 or (score>=.44 and j is not None):
            status = "busy"
        elif score<=.34 and j is None:
            status = "free"
        else:
            status = "review"
        if j is not None and status=="busy":
            used.add(j)
        rows.append(dict(id=slot["id"],polygon=slot["polygon"],status=status,
                         cnn=round(pc,5),mobile=round(pm,5),box=j,added=slot.get("added",False)))
    return dict(slots=rows, boxes=boxes, outside=[i for i in range(len(boxes)) if i not in used],
                curbs=proposals, size=[im.shape[1],im.shape[0]])


def counts(result):
    return {key:sum(s['status']==key for s in result['slots']) for key in ('free','busy','review')}


def draw(im, result, layer="Combined"):
    annotated = im.copy()
    if layer=="Original":
        return annotated
    w = im.shape[1]
    thickness = max(2,round(w/720))
    if layer in ("Combined","Spaces"):
        for s in result['slots']:
            p = np.int32(s['polygon'])
            line = 1 if (np.ptp(p[:,0])<42 or np.ptp(p[:,1])<39) else thickness
            cv2.polylines(annotated,[p],True,COLORS[s['status']],line,cv2.LINE_AA)
    if layer in ("Combined","Vehicles"):
        for j in (result["outside"] if layer=="Combined" else range(len(result["boxes"]))):
            x,y,r,b,p = result["boxes"][j]
            cv2.rectangle(annotated,(x,y),(r,b),COLORS["vehicle"],1 if r-x<46 else thickness,cv2.LINE_AA)
        if layer=="Combined":
            for poly in result.get('suggestions',[]):
                cv2.polylines(annotated,[np.int32(poly)],True,COLORS['review'],2,cv2.LINE_AA)
            for poly in result.get('curbs',[]):
                cv2.polylines(annotated,[np.int32(poly)],True,COLORS['curb'],2,cv2.LINE_AA)
    return annotated

