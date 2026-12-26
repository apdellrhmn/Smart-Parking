"""Run the same live analysis as the desktop app on any readable parking photo."""
import argparse
import json
from pathlib import Path
import cv2
from wide import assess, counts, read_image, draw, validate
from camera import recognize, painted_rows


def analyze(path, custom=None):
    frame=read_image(path)
    if custom is None:
        name,table=recognize(frame,path)
    else:
        name,table="Custom map",validate(custom,frame)
    suggestions=[]
    if table is None:
        table=dict(image_size=list(frame.shape[1::-1]),slots=[])
        name="New camera"
        suggestions=painted_rows(frame)
    result=assess(frame,table)
    result["layout"]=name
    result["suggestions"]=suggestions
    return frame,result,table


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("image",type=Path)
    a.add_argument("--map",type=Path)
    a.add_argument("--out",type=Path,default=Path("analysis.png"))
    args=a.parse_args()
    cv2.setNumThreads(5)
    mapping=json.loads(args.map.read_text(encoding="utf-8-sig")) if args.map else None
    im,result,_=analyze(args.image,mapping)
    if args.out.suffix.lower() not in (".png",".jpg",".jpeg") or args.image.resolve()==args.out.resolve():
        a.error("Choose a new .png or .jpg path.")
    cv2.imencode(args.out.suffix,draw(im,result))[1].tofile(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(result,indent=2))
    print(result["layout"],"Vehicles",len(result["boxes"]),"Spaces",counts(result) if result["slots"] else "unconfirmed")

