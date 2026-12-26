"""Score the PUCPR validation slots with the matching camera map."""
from app import *
from slots.occupancy_logic import crop_to_area,slot_box,iou
from models.yolo.onnx_detector import detect
import csv,zipfile,json
z=zipfile.ZipFile(sys.argv[1])
rows=list(csv.DictReader(open('report/baseline_val.csv')))
out=[]
cache={}
for r in rows:
    if not r['crop'].startswith('pucpr_'):continue
    name,idx=r['crop'][:-4].rsplit('_s',1)
    if name not in cache:
        layout=json.load(open('slots/'+name.split('_')[0]+'.json'))
        slots=layout['slots']
        area,(dx,dy)=crop_to_area(np.zeros(layout['image_size'][::-1],np.uint8),[slot_box(s) for s in slots])
        frame=cv2.imdecode(np.frombuffer(z.read('data/detection/images/val/'+name+'.jpg'),np.uint8),1)
        assert frame.shape[:2]==area.shape,(name,area.shape,frame.shape)
        boxes=[(a+dx,b+dy,c+dx,d+dy) for a,b,c,d,_ in detect(frame)]
        cache[name]={s['id']:any(iou(slot_box(s),box)>.3 for box in boxes) for s in slots}
    out.append([r['crop'],r['dataset_label'],'occupied' if cache[name][int(idx)] else 'empty'])
with open('report/yolo_val.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['crop','dataset_label','prediction']);w.writerows(out)
print(len(cache),len(out))
