"""Supervised calibration of two matched local interfaces. Never actuates."""
from pathlib import Path
from hashlib import sha256
from time import monotonic
import argparse
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from porthole_cell import match,advance
from porthole_light import features
from porthole_practice import PRACTICE,TEST,ALPHA,FIXTURE

BATCH=64
WINDOW=8
UPDATES=800
RATE=.003
H={"rc":21,"gru":16}


class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.cue=nn.Linear(144,24,bias=False)
        self.field=nn.Linear(144,24,bias=False)
        self.kind=kind
        n=H[kind]
        if kind=="rc":
            self.cell=nn.Linear(n+15,n*2)
        else:
            self.cell=nn.GRUCell(15,n)
        self.out=nn.Linear(n,3)

    def optics(self,x,y):
        return 18.*(F.normalize(self.cue(x))[:,None,:]*F.normalize(self.field(y),dim=2)).sum(2)

    def motor(self,x,v):
        if self.kind=="rc":
            k,q=self.cell(torch.cat([x,v],-1)).chunk(2,-1)
            v=v+k.sigmoid()*(q.tanh()-v)
        else:
            v=self.cell(x,v)
        y=self.out(v)
        direction=y[:,:2].tanh()
        return direction/direction.norm(dim=-1,keepdim=True).clamp_min(1.),y[:,2],v


def examples(rng,locations):
    # Training cues include overshoot, close pauses and corrections from
    # off-route locations. Each target comes from a labelled practice image.
    n=len(locations)
    far=rng.random((n,2))*[799,449]
    err=locations-far
    angle=rng.uniform(0,2*np.pi,n)
    radius=rng.uniform(0,48,n)
    radius[n//2:]=rng.uniform(0,10,n-n//2)
    err[n//4:]=(np.column_stack((np.cos(angle),np.sin(angle)))*radius[:,None])[n//4:]
    request=np.zeros(n)
    states=[]
    for j in range(WINDOW):
        r=np.linalg.norm(err,axis=1)
        push=(r<3.8)&(request==0)
        d=err/np.maximum(6.,r)[:,None]
        d[push|(request>0)]=0
        states.append((features(err,request),d.astype(np.float32),push.astype(np.float32)))
        err=err-d*6+rng.normal(0,.25,(n,2))
        # A separate release is the demonstration. Repeat subsequent
        # presses only in practice windows which lack all edit feedback.
        request=push.astype(float)
    return [(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(z)) for x,y,z in states]


def parameters(net):
    return {k:v.detach().numpy().copy() for k,v in net.named_parameters()}


@torch.inference_mode()
def verify(net,arrays):
    n=31
    x=torch.from_numpy(arrays["cue"][:n])
    y=torch.from_numpy(arrays["field"][:n])
    p=parameters(net)
    z=match(p,x.numpy(),y.numpy())
    gap=float(np.max(np.abs(z-net.optics(x,y).numpy())))
    a=torch.zeros(n,H[net.kind])
    b=a.numpy()
    for features0,_,_ in examples(np.random.default_rng(88),arrays["xy"][:n]):
        d,w,a=net.motor(features0,a)
        expected=torch.cat([6*d,w.sigmoid()[:,None]],1).numpy()
        action,b=advance(p,net.kind,features0.numpy(),b)
        gap=max(gap,float(np.max(np.abs(expected-action))),float(np.max(np.abs(a.numpy()-b))))
    if gap>5.e-5:
        raise ValueError("export drift")
    return gap


def train(kind,seed,root):
    folder=root/("v2porthole"+kind+str(seed))
    folder.mkdir(exist_ok=False)
    source=root/"v2portholeschool"
    dataset=source/"eyes.npz"
    info=json.loads((source/"receipt.json").read_bytes())
    assert info["fixture"]==FIXTURE and not set(PRACTICE).intersection(TEST)
    assert info["array"]==sha256(dataset.read_bytes()).hexdigest()
    with np.load(dataset,allow_pickle=False) as handle:
        arrays={k:v for k,v in handle.items()}
    n=len(PRACTICE)*len(ALPHA)
    assert len(arrays["cue"])==n
    torch.set_num_threads(1)
    torch.manual_seed(5653+seed)
    rng=np.random.default_rng(87909+seed)
    net=Model(kind)
    opt=torch.optim.Adam(net.parameters(),lr=RATE)
    curves=[]
    t=monotonic()
    with (folder/"steps.jsonl").open("x",encoding="ascii") as f:
        for i in range(1,UPDATES+1):
            opt.zero_grad(set_to_none=True)
            ix=rng.integers(0,n,BATCH)
            cue=torch.from_numpy(arrays["cue"][ix])
            optic=torch.from_numpy(arrays["field"][ix])
            labels=torch.from_numpy(arrays["index"][ix]).long()
            logits=net.optics(cue,optic)
            optical=F.cross_entropy(logits,labels)
            v=torch.zeros(BATCH,H[kind])
            state=examples(rng,arrays["xy"][ix])
            motor=0.
            contact=0.
            for xx,yy,zz in state:
                move,down,v=net.motor(xx,v)
                motor=motor+F.mse_loss(move,yy)/WINDOW
                contact=contact+F.binary_cross_entropy_with_logits(down,zz)/WINDOW
            loss=optical+2*motor+contact
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                row=dict(update=i,optic=float(optical),body=float(motor),pressure=float(contact),grad=float(grad),
                         hit=int((labels==logits.argmax(1)).sum()))
                f.write(json.dumps(row,allow_nan=False)+"\n")
                if i in (1,100,400,800):
                    f.flush()
                    curves.append(row)
                    print(kind,seed,i,row["hit"],round(row["body"],5),round(row["pressure"],5),flush=True)
    gap=verify(net,arrays)
    export=folder/"go.npz"
    np.savez(export,**parameters(net))
    doc=dict(kind=kind,seed=seed,n=n,steps=UPDATES,rate=RATE,batch=BATCH,length=WINDOW,seconds=monotonic()-t,
             training=info["array"],stimuli=info["hash"],weights=sha256(export.read_bytes()).hexdigest(),
             shared=2*144*24,count=sum(p.numel() for p in net.parameters()),gap=gap,curve=curves,
             code={name:sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest() for name in
                   ("porthole_cell","porthole_train","porthole_light","porthole_practice")})
    with (folder/"fit.json").open("x",encoding="ascii") as f:
        json.dump(doc,f,allow_nan=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("kind",choices=H)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("root",type=Path)
    opt=cli.parse_args()
    train(opt.kind,opt.seed,opt.root)
