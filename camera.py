"""Register familiar camera views and find repeated painted lines on unfamiliar ones."""
from functools import lru_cache
import hashlib, json
import cv2
import numpy as np
from wide import layout, PHOTOS, ROOT, read_image, KEYS, sample_key, validate
from slots.occupancy_logic import slot_box, iou


def transform(table, matrix, im):
    h,w=im.shape[:2]
    def move(points):
        src=np.float32(points).reshape(1,-1,2)
        return np.rint(cv2.perspectiveTransform(src,matrix)[0]).astype(int)
    result=dict(image_size=[w,h],slots=[],curbs=[],obstacles=[])
    for group in ("slots","curbs"):
        for s in table.get(group,[]):
            p=move(s["polygon"])
            if (np.all(p>=[-2,-2]) and np.all(p<[w+2,h+2])):
                p=p.clip([0,0],[w-1,h-1]).astype('int32')
                if cv2.isContourConvex(p) and abs(cv2.contourArea(p))>=36:
                    result[group].append({**s,"polygon":p.tolist()})
    for poly in table.get("obstacles",[]):
        result["obstacles"].append(move(poly).tolist())
    result["min_area"]=table.get("min_area",0)*abs(np.linalg.det(matrix[:2,:2]))
    return validate(result,im)


def features(image):
    # Compute coordinates in the original pixel system even for large photos.
    h,w=image.shape[:2]
    scale=min(1.,1152/max(h,w))
    gray=cv2.cvtColor(cv2.resize(image,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
    k,d=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.025).detectAndCompute(gray,None)
    return np.float32([p.pt for p in k])/scale,d


@lru_cache(1)
def templates():
    files=[(sample_key(p),p) for p in sorted((PHOTOS/"own_samples").glob("*.jpg"))]
    files.extend((p.stem+"_crop",p) for p in sorted((PHOTOS/"references").glob("*.jpg")))
    return [(key,*features(read_image(p))) for key,p in files]


@lru_cache(1)
def fingerprints():
    info=ROOT/"report/wide/scenes.json"
    if not info.exists():return {}
    return {v["sha256"]:v["layout"] for v in json.loads(info.read_text()).values()}


def recognize(frame,path=None):
    if path:
        key=fingerprints().get(hashlib.sha256(path.read_bytes()).hexdigest())
        if key:
            return key,validate(layout(key),frame)
    dst,d=features(frame)
    if d is None or len(dst)<16:return None,None
    h,w=frame.shape[:2]
    best=0
    answer=(None,None)
    for key,src,ref in templates():
        pairs=cv2.BFMatcher().knnMatch(ref,d,k=2)
        good=[i for i,j in pairs if i.distance<.72*j.distance]
        if len(good)<12:continue
        a=np.float32([src[i.queryIdx] for i in good])
        b=np.float32([dst[i.trainIdx] for i in good])
        H,mask=cv2.findHomography(a,b,cv2.RANSAC,max(2.5,max(w,h)*.003))
        if H is None:continue
        valid=mask.ravel().astype(bool)
        n=valid.sum()
        if n<12 or n<.45*len(good):continue
        span=cv2.contourArea(cv2.convexHull(b[valid]))/(w*h)
        if span<.105:continue
        sx,sy=layout(key)['image_size']
        outline=cv2.perspectiveTransform(np.float32([[[0,0],[sx,0],[sx,sy],[0,sy]]]),H)[0]
        if not cv2.isContourConvex(outline) or cv2.contourArea(outline,oriented=True)<.48*w*h:continue
        lengths=np.linalg.norm(np.roll(outline,-1,axis=0)-outline,axis=1)
        if np.max(lengths/np.roll(lengths,2))>1.55:continue
        table=transform(layout(key),H,frame)
        quality=n*span
        if quality>best and len(table['slots'])>=5:
            best=quality
            answer=(key+" aligned",table)
    return answer


def row_polygons(corners, count):
    """Four ordered row corners, with edge 1-2 running across the bays."""
    quad=np.float32(corners)
    if quad.shape!=(4,2) or not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad))<64*count:
        raise ValueError("Use four corners around a convex row, in order.")
    matrix=cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),quad)
    cells=[]
    for j in range(count):
        l,r=j/count,(j+1)/count
        cell=cv2.perspectiveTransform(np.float32([[[l,0],[r,0],[r,1],[l,1]]]),matrix)[0]
        p=np.rint(cell).astype("int32")
        if not cv2.isContourConvex(p) or cv2.contourArea(p)<45:
            raise ValueError("The row is too small for this many spaces.")
        cells.append(p.tolist())
    return cells


def painted_rows(im):
    """Candidate bays between triples of painted stripes. Never count automatically."""
    h,w=im.shape[:2]
    scale=min(1.,1100/max(w,h))
    im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    white=cv2.inRange(hsv,(0,0,135),(180,70,255))
    yellow=cv2.inRange(hsv,(12,70,95),(40,255,255))
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    near=cv2.GaussianBlur(gray,(0,0),6)
    bright=cv2.subtract(gray,near)>15
    paint=((white|yellow)*bright).astype(np.uint8)
    m=max(20,round(max(im.shape)*.038))
    lines=cv2.HoughLinesP(paint,1,np.pi/180,threshold=max(16,int(m*.62)),minLineLength=m,maxLineGap=6)
    if lines is None:return []
    stripes=[]
    for l in sorted(lines.reshape(-1,4).astype(float),key=lambda t:-np.linalg.norm(t[:2]-t[2:])):
        a,b=l[:2],l[2:]
        length=np.linalg.norm(b-a)
        center=(a+b)/2
        d=(b-a)/length
        if any(abs(v@d)>.97 and abs((center-c)@np.array([-d[1],d[0]]))<8
               and abs((center-c)@d)<.5*length for c,v,_ in stripes):continue
        stripes.append((center,d,length))
        if len(stripes)==120:break
    cells=[]
    for c,d,L in stripes:
        normal=np.array([-d[1],d[0]])
        group=[]
        for u,v,k in stripes:
            gap=(u-c)@normal
            if abs(d@v)>.985 and abs((u-c)@d)<.33*L and .65<k/L<1.45 and .27*L<abs(gap)<.87*L:
                group.append((gap,u,v*np.sign(d@v),k))
        left,right=[[e for e in group if e[0]*s>0] for s in (-1,1)]
        if not (left and right):continue
        p,q=[min(side,key=lambda e:abs(e[0])) for side in (left,right)]
        if min(abs(p[0]/q[0]),abs(q[0]/p[0]))<.65:continue
        for _,u,v,k in (p,q):
            pts=np.rint(np.array([c-.5*d*L,u-.5*v*k,u+.5*v*k,c+.5*d*L])/scale).clip([0,0],[w-1,h-1]).astype("int32")
            if not cv2.isContourConvex(pts):continue
            rect=slot_box({"polygon":pts})
            if any(iou(rect,slot_box({"polygon":b}))>.42 for b in cells):continue
            cells.append(pts.tolist())
    return cells[:80]

