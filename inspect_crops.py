"""Compare saved validation crops with crops reconstructed from the parking area."""
import numpy as np,cv2,csv,zipfile,json,sys
from pathlib import Path
from slots.occupancy_logic import crop_to_area,slot_box,crop_box
z=zipfile.ZipFile(sys.argv[1])
d=json.load(open('slots/pucpr.json'))
area,(x,y)=crop_to_area(np.zeros(d['image_size'][::-1],np.uint8),[slot_box(s) for s in d['slots']])
print(area.shape,x,y)
rows=[]
for path in sorted(Path('report/flagged_frames').glob('*.jpg')):
 frame=cv2.imread(str(path))
 print(frame.shape)
 for slot in d['slots']:
    name=path.stem+'_s%03d.jpg'%slot['id']
    labels=[l for l in ['empty','occupied'] if 'data/classification/val/'+l+'/'+name in z.NameToInfo]
    if not labels:continue
    l=labels[0]
    stored=cv2.imdecode(np.frombuffer(z.read('data/classification/val/'+l+'/'+name),np.uint8),1)
    box=np.array(slot_box(slot))-[x,y,x,y]
    rebuilt=crop_box(frame,box)
    score=np.corrcoef(stored.flatten()[::20],rebuilt.flatten()[::20])[0,1]
    rows.append([name,l,round(score,4)])
with open('report/crop_audit.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['crop','label','pixel_correlation']);w.writerows(rows)
print(len(rows),np.percentile([r[-1] for r in rows],[0,10,50,90,100]))
