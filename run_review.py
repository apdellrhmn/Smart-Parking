"""Compare the HOG baseline with brightness and shadow augmentation on training crops."""
import csv,zipfile,sys,collections,json,joblib
from pathlib import Path
import cv2,numpy as np
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from models.classical.predict_classical import features,WEIGHTS
rng=np.random.default_rng(42)
def augment(img):
    h,w=img.shape[:2]
    mask=np.ones((h,w),np.float32)
    cv2.fillPoly(mask,[np.int32([[0,0],[int(w*rng.uniform(.3,.95)),0],[int(w*rng.uniform(.05,.8)),h],[0,h]])],float(rng.uniform(.4,.8)))
    return np.clip(img*mask[:,:,None]*rng.uniform(.8,1.25)+rng.uniform(-20,20),0,255).astype('uint8')
z=zipfile.ZipFile(sys.argv[1])
assert z.testzip() is None
seen={};counts=collections.Counter()
A=[];B=[];Y=[];V=[];T=[];names=[]
for p in sorted(z.namelist()):
    if not p.startswith('data/classification/') or not p.endswith('.jpg'):continue
    _,_,s,l,n=p.split('/')
    lot,weather,day=n.split('_')[:3]
    assert seen.setdefault((lot,day),s)==s
    counts[s,l]+=1
    if s=='test':continue
    im=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),1)
    if s=='train':
        A.append(features(im));B.append(features(augment(im)));Y.append(l)
    elif s=='val':
        V.append(features(im));T.append(l);names.append(n)
print(counts,len(seen),flush=True)
assert sum(counts.values())==14856
rows=[]
for label,x,y in [('baseline',A,Y),('lighting_shadow',A+B,Y+Y)]:
    m=LinearSVC(C=1,random_state=42,max_iter=10000).fit(np.stack(x),y)
    joblib.dump(m,WEIGHTS if label=='baseline' else WEIGHTS.with_name('augmented.joblib'))
    pred=m.predict(V); true=np.array(T)
    with open('report/'+label+'_val.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['crop','dataset_label','prediction']);w.writerows(zip(names,T,pred))
    for subset,mask in [('all',np.ones(len(T),bool)),('outside_flagged_day',np.array(['pucpr_sunny_2012-11-06' not in n for n in names]))]:
        t=true[mask];p=pred[mask]
        tn,fp,fn,tp=confusion_matrix(t,p,labels=['empty','occupied']).ravel()
        pr,re,f1,_=precision_recall_fscore_support(t,p,average='binary',pos_label='occupied')
        row=dict(method=label,validation=subset,n=len(t),accuracy=(p==t).mean(),precision=pr,recall=re,F1=f1,TN=tn,FP=fp,FN=fn,TP=tp)
        print(row,flush=True);rows.append(row)
with open('report/validation.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
