"""Write a separate archive using a fixed camera and day manifest."""
import sys,csv,zipfile
from pathlib import Path
rows=list(csv.DictReader(Path(__file__).with_name('proposed_split.csv').open()))
mapping={(r['lot'].lower(),r['weather'].lower(),r['day']):r['split'] for r in rows}
def target(name):
    parts=name.split('/')
    if name.endswith('/'):return None
    if name=='data/splits/split_by_day.csv':return name
    if name.startswith('data/classification/'):idx=2
    elif name.startswith(('data/detection/images/','data/detection/labels/')):idx=3
    else:return name
    parts[idx]=mapping[tuple(parts[-1].lower().split('_')[:3])]
    return '/'.join(parts)
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as src:
        names=[(n,target(n)) for n in src.namelist() if not n.endswith('/')]
        assert len(set(t for n,t in names))==len(names)
        assert len([n for n,t in names if n.startswith('data/classification/') and n.endswith('.jpg')])==14856
        with zipfile.ZipFile('parking_regrouped.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
            for n,t in names:
                data=Path(__file__).with_name('proposed_split.csv').read_bytes() if n=='data/splits/split_by_day.csv' else src.read(n)
                out.writestr(t,data)
