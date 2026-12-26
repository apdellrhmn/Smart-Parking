"""Generate offline gallery outputs. No labels are accessed by this file."""
import argparse
from hashlib import sha256
import time
from wide import ROOT, PHOTOS, samples, sample_key, assess, layout, read_image, scan, counts
import cv2, csv, json
from pathlib import Path


def build(cache=None):
    start = time.monotonic()
    cv2.setNumThreads(5)
    output = ROOT/"report/wide"
    output.mkdir(parents=True,exist_ok=True)
    data = {}
    summary = []
    for index,p in enumerate(samples()):
        im = read_image(p)
        key = sample_key(p)
        boxes = None
        if cache:
            file = Path(cache)/(p.stem+".json")
            if file.exists():
                boxes = json.loads(file.read_text())
        res = assess(im,layout(key),boxes)
        res["layout"] = key
        res["sha256"] = sha256(p.read_bytes()).hexdigest()
        res["src"] = p.relative_to(ROOT).as_posix()
        data[p.name] = res
        summary.append(dict(file=p.name, layout=key, **counts(res), vehicles=len(res['boxes']),
                            total=len(res['slots']),unassigned=len(res['outside']),curb_hints=len(res['curbs'])))
        if index%30==0: print(index,round(time.monotonic()-start,1),flush=True)
    assert len({r["sha256"] for r in data.values()}) == len(data)
    (output/"scenes.json").write_text(json.dumps(data,separators=(',',':')))
    with (output/"gallery.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print('Completed',len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boxes",help="Developer option for reusing detector outputs on identical files")
    build(parser.parse_args().boxes)

