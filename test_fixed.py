"""Fixed models on unseen days. No labels are inferred or corrected."""
import csv,sys,zipfile,json
from pathlib import Path
import cv2,numpy as np,torch
from inference import MODELS
from importlib import import_module
from slots.occupancy_logic import slot_box,crop_to_area,iou
from models.yolo.onnx_detector import detect

def evaluate(path):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    z=zipfile.ZipFile(path)
    methods=['classical','cnn32','mobile32','yolo']
    classifiers=[import_module(MODELS[m][0]).predict for m in methods[:-1]]
    files=sorted(p for p in z.namelist() if p.startswith('data/classification/test/') and p.endswith('.jpg'))
    assert len(files)==2520
    def read(p):return cv2.imdecode(np.frombuffer(z.read(p),np.uint8),1)
    d=json.load(open('slots/pucpr.json'))
    slots=d['slots']
    area,(dx,dy)=crop_to_area(np.zeros(d['image_size'][::-1],np.uint8),[slot_box(s) for s in slots])
    cache={};rows=[]
    for p in files:
        name=p.split('/')[-1];stem,idx=name[:-4].rsplit('_s',1)
        image=read(p)
        row=[name,p.split('/')[3]]+[fn(image) for fn in classifiers]
        if stem.startswith('pucpr_'):
            if stem not in cache:
                frame=read('data/detection/images/test/'+stem+'.jpg')
                assert frame.shape[:2]==area.shape
                boxes=[(x+dx,y+dy,u+dx,v+dy) for x,y,u,v,_ in detect(frame)]
                cache[stem]={s['id']:any(iou(slot_box(s),b)>.3 for b in boxes) for s in slots}
            row.append('occupied' if cache[stem][int(idx)] else 'empty')
        else:row.append('')
        rows.append(row)
    assert len(cache)==15 and len({r[0] for r in rows})==2520
    with open('report/test_predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['crop','archived_label']+methods);w.writerows(rows)
    with open('report/test_results.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['scope','model','n','accuracy','precision','recall','F1','TN','FP','FN','TP'])
        for group in ['pucpr','all','ufpr04','ufpr05']:
            subset=[r for r in rows if group=='all' or r[0].startswith(group+'_')]
            for i,m in enumerate(methods,2):
                if any(not r[i] for r in subset):continue
                tn,fp,fn,tp=[sum(r[1]==a and r[i]==b for r in subset) for a in ['empty','occupied'] for b in ['empty','occupied']]
                w.writerow([group,m,len(subset),(tn+tp)/len(subset),tp/max(1,tp+fp),tp/max(1,tp+fn),2*tp/max(1,2*tp+fp+fn),tn,fp,fn,tp])
if __name__=='__main__':evaluate(sys.argv[1])
