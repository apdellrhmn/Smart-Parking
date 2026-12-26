"""Score the original labeled spaces only, using the supplied occupied-space boxes."""
from pathlib import Path
import csv,json
from slots.occupancy_logic import slot_box,iou
from wide import ROOT
out=ROOT/"report/wide"


def evaluate():
    data=json.loads((out/"scenes.json").read_text())
    rows=[]
    for name,r in data.items():
        if not r["layout"].endswith("_crop"):
            continue
        camera=name.split("_")[0]
        width,height=r["size"]
        spaces={s["id"]:s for s in r["slots"] if not s["added"]}
        assert len(spaces)=={"pucpr":100,"ufpr04":28,"ufpr05":40}[camera]
        occupied=set()
        label=(out/"labels"/Path(name).with_suffix(".txt")).read_text()
        for line in label.splitlines():
            if not line.strip():continue
            _,x,y,w,h=map(float,line.split())
            rect=((x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height)
            overlap,idx=max((iou(slot_box(s),rect),i) for i,s in spaces.items())
            if overlap < .60 or idx in occupied:
                raise ValueError((name,idx,overlap,rect))
            occupied.add(idx)
        for idx,s in spaces.items():
            rows.append(dict(camera=camera,file=name,id=idx,reference="busy" if idx in occupied else "free",
                             prediction=s["status"]))
    results=[]
    for cam in ["pucpr","ufpr04","ufpr05","all"]:
        group=[r for r in rows if cam=="all" or r["camera"]==cam]
        review=sum(r["prediction"]=="review" for r in group)
        correct=sum(r["prediction"]==r["reference"] for r in group)
        fn=sum(r["reference"]=="busy" and r["prediction"]=="free" for r in group)
        fp=sum(r["reference"]=="free" and r["prediction"]=="busy" for r in group)
        n=len(group)
        assert review+fn+fp+correct==n
        result=dict(camera=cam,frames=len({r["file"] for r in group}),total=n,review=review,
                    answered=n-review,correct=correct,false_vacant=fn,false_occupied=fp,
                    coverage=round((n-review)/n,6),accuracy_answered=round(correct/(n-review),6),
                    correct_over_total=round(correct/n,6))
        print(result)
        results.append(result)
    for filename,table in [('test_by_slot.csv',rows),('test_results.csv',results)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)


if __name__=="__main__":
    evaluate()

