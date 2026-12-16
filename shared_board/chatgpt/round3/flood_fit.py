"""R3FLOOD. Backpropagate all sixteen local updates from next actions."""
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_train import checksum,HOME,OUT,save
from flood_world import practice,fingerprint,TRAIN,LIMIT,LENGTH
from flood_cell import Field,CODE,TAGS,size,objective

TICKS=16
UD=3200
BATCH=32


def course(seed,dev):
    examples=practice(seed)
    g=torch.Generator().manual_seed(486677+seed)
    order=torch.randint(TRAIN,size=(UD,BATCH),generator=g)
    return tuple(x.to(dev) for x in examples),order.to(dev),fingerprint(*examples,order)


def check(dev):
    torch.manual_seed(915911)
    rgb,y,valid=practice(456,16)
    rgb,y,valid=rgb.to(dev),y.to(dev),valid.to(dev)
    sizes=[]
    for f in "CG":
        model=Field(f,"S").to(dev)
        sizes.append(size(model))
        for op in ("S","A"):
            model.zero_grad(set_to_none=True)
            model.rule=op
            q=model(rgb,TICKS)
            loss,_=objective(q,y,valid)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and
                     torch.isfinite(p.grad).all() for p in model.parameters())
            # Perturb the centre of one card, keep distant sites fixed.
            with torch.no_grad():
                h=model.initial(rgb)
                inputs=rgb.clone()
                inputs[0,6,6]=1.-inputs[0,6,6]
                a,b=h,h
                for i in range(1,6):
                    a,b=model.step(rgb,a),model.step(inputs,b)
                    grid=torch.arange(LENGTH,device=dev)
                    far=(grid[:,None]-6).abs()+(grid[None,:]-6).abs()>=i
                    assert torch.equal(a[:,far],b[:,far]) and a.abs().max()<=1.0001
    assert max(sizes)<1.01*min(sizes)
    print("parameters",sizes,"derivatives and propagation speed verified",flush=True)


class Updates:
    def __init__(self,net,example,dev):
        self.net=net
        self.x=tuple(t.clone() for t in example)
        self.opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.0001,fused=dev=="cuda")
        self.graph=None
        if dev=="cuda":
            temp=torch.cuda.Stream()
            temp.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(temp):
                for _ in range(3):
                    self.differentiate()
            torch.cuda.current_stream().wait_stream(temp)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.differentiate()

    def differentiate(self):
        x,y,mask=self.x
        self.opt.zero_grad(set_to_none=True)
        loss,accuracy=objective(self.net(x,TICKS),y,mask)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.)
        self.stats=torch.stack([loss.detach(),accuracy.detach(),grad])

    def __call__(self,example):
        for dest,v in zip(self.x,example,strict=True):
            dest.copy_(v)
        if self.graph is None:
            self.differentiate()
        else:
            self.graph.replay()
        self.opt.step()
        return self.stats.clone()


def fit(tag,dev,data):
    seed=int(tag[-1])
    torch.manual_seed(785455+seed)
    model=Field(*tag[:2]).to(dev)
    prev=checksum(model)
    inputs,order,stamp=data
    next_batch=lambda j:tuple(v.index_select(0,j) for v in inputs)
    start=int(time.time())
    run=Updates(model,next_batch(order[0]),dev)
    curve=[]
    stats=[]
    for i,b in enumerate(order.unbind(),1):
        stats.append(run(next_batch(b)))
        if i==1 or i%100==0:
            s=torch.stack(stats)
            assert torch.isfinite(s).all()
            loss,accuracy,grad=s.mean(0).tolist()
            curve.append(dict(step=i,n=len(stats),loss=loss,accuracy=accuracy,grad=grad))
            stats.clear()
            if i==1 or i%500==0:
                print(tag,i,round(loss,5),round(accuracy,5),int(time.time())-start,flush=True)
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    model=model.cpu().eval().requires_grad_(False)
    stamp2=checksum(model)
    assert stamp2!=prev
    torch.save(model.state_dict(),folder/(tag+".pt"))
    save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=seed,steps=UD,batch=BATCH,
            practice=stamp,parameters=size(model),examples=TRAIN,initial=prev,model=stamp2,
            curve=curve,ticks=TICKS,extent=LENGTH,max_target=LIMIT,started=start,ended=int(time.time())))
    return model.to(dev)


if __name__=="__main__":
    torch.set_num_threads(1)
    check("cpu")
