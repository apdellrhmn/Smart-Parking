import csv
from pathlib import Path
def data(m):
    with open('report/'+m+'_val.csv') as f:return {r['crop']:(r['dataset_label'],r['prediction']) for r in csv.DictReader(f)}
models={m:data(m) for m in ('baseline','cnn32','yolo')}
base=models['baseline']
assert set(base)==set(models['cnn32'])
common=set(models['yolo'])
assert len(common)==1500 and common.issubset(base)
with open('report/comparison.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['scope','model','count','accuracy','precision','recall','F1','TN','FP','FN','TP'])
 for scope,names in [('all_val',set(base)),('PUCPR',common),('PUCPR_without_2012-11-06',{n for n in common if '2012-11-06' not in n})]:
    for m,d in models.items():
        if not names.issubset(d):continue
        assert all(d[n][0]==base[n][0] for n in names)
        tn,fp,fn,tp=[sum(d[n]==(t,p) for n in names) for t in ('empty','occupied') for p in ('empty','occupied')]
        w.writerow([scope,m,len(names),(tn+tp)/len(names),tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),tn,fp,fn,tp])
