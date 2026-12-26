"""Train half-width MobileNetV2 from scratch on grouped crops."""
import cv2,numpy as np,torch
from models.classification.model import build_model,CLASSES
from preprocessing.steps import prepare_for_model

def small_input(img):
    return cv2.resize(prepare_for_model(img),(32,32),interpolation=cv2.INTER_AREA)

def mobile():
    from torchvision.models import mobilenet_v2
    return mobilenet_v2(width_mult=0.5,num_classes=2)
def train(path):
    import csv,zipfile
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net=mobile().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    loss_fn=torch.nn.CrossEntropyLoss()
    z=zipfile.ZipFile(path)
    def data(split):
        files=sorted(p for p in z.namelist() if p.startswith('data/classification/'+split+'/') and p.endswith('.jpg'))
        x=torch.from_numpy(np.stack([small_input(cv2.imdecode(np.frombuffer(z.read(p),np.uint8),1)) for p in files]))
        y=torch.tensor([CLASSES.index(p.split('/')[3]) for p in files])
        return x,y,files
    x,y,_=data('train');v,t,names=data('val')
    assert len(x)==9816 and len(v)==2520
    print(len(x),len(v))
    for epoch in range(10):
        net.train()
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            loss=loss_fn(net(x[i].permute(0,3,1,2)),y[i])
            loss.backward();opt.step()
        print('epoch',epoch+1,loss.item(),flush=True)
    net.eval()
    torch.save(net.state_dict(),'models/classification/mobile32.pt')
    with torch.no_grad():
        pred=torch.cat([net(b.permute(0,3,1,2)).argmax(1) for b in v.split(128)])
    with open('report/mobile32_val.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['crop','dataset_label','prediction'])
        for p,a,b in zip(names,t,pred):w.writerow([p.split('/')[-1],CLASSES[a],CLASSES[b]])
    print(torch.bincount(2*t+pred,minlength=4))
if __name__=='__main__':
    import sys
    train(sys.argv[1])
