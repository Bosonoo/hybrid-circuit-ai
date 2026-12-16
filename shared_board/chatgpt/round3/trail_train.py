"""R3T. Train only from the last pointing choice in a short conversation."""
import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import Packet, Sender, create, think, connect, beat, HOME, OUT, CODE, checksum
from trail_world import prepare, batch, fingerprint, STEPS, BATCH
from exchange_train import Practice, settings, size, save


class Lesson(Practice):
    def differentiate(self):
        self.optimizer.zero_grad(set_to_none=True)
        result,_=self.net(self.inputs)
        x=result.point
        loss=F.cross_entropy(x/4.,self.targets)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.net.control.parameters(),2.)
        self.row=torch.stack((loss.detach(),grad,(x.detach().argmax(-1)==self.targets).sum(),
                              self.targets.ge(0).sum()))


@torch.no_grad()
def checks(model,sample):
    packet,y=sample
    assert int(y.min())>=0 and int(y.max())<=3 and len(y)==BATCH
    st=model.observe(packet)
    part=None
    for data in zip(*(x.split(1,1) for x in packet),strict=True):
        part=model.observe(Packet(*data),part)
    fields=lambda s:(*s.sensory,*s[1:])
    err=max(float((a-b).abs().max()) for a,b in zip(fields(part),fields(st),strict=True))
    assert err<.002,err
    assert st.conductance.min()>=0 and st.conductance.sum(-1).max()<=1.0001
    start=st.charge.clone()
    copy=st.conductance.clone()
    tail=think(st,8)
    assert torch.equal(start,st.charge) and torch.equal(copy,tail.conductance)
    drift=float((tail.charge.sum(-1)-1).abs().max())
    assert drift<1.e-4 and float(tail.charge.min())>=0
    assert all(torch.isfinite(v).all() for v in model.output(tail))
    return dict(replay=err,mass=drift)


def smoke(dev):
    torch.manual_seed(758326)
    sizes=[size(Sender(a)) for a in "CG"]
    assert max(sizes)<1.01*min(sizes)
    # Test a controlled write, reversal of direction and overwrite.
    x=torch.eye(3,device=dev).expand(2,4,3,3)
    w=torch.zeros_like(x)
    pair=torch.zeros(2,3,3,device=dev)
    pair[:,1,0]=1.
    unit=torch.ones(2,device=dev)
    w=connect(w,x,pair,unit)
    pair[:,1,0]=0.
    pair[:,1,2]=1.
    y=connect(w,x,pair,unit)
    assert (w[:,:,1,0]==1).all() and (y[:,:,1,2]==1).all() and (y[:,:,1,0]==0).all()
    assert torch.equal(y,connect(y,x,pair,unit*0))
    words,cards,data,stamp=prepare(1,dev,2)
    example=batch(words,cards,data[0])
    for name in ("CPE1","GPE1"):
        model=create(name,dev,True)
        print("practice",name,checks(model,example),sizes,flush=True)
        old,base=checksum(model.control),checksum(model.body)
        optimizer=Lesson(model,*example,capture=dev=="cuda")
        values=optimizer.update(*example)
        assert torch.isfinite(values).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.control.parameters())
        assert checksum(model.control)!=old and checksum(model.body)==base
        assert all(p.grad is None for p in model.body.parameters())
        print("ok",name,stamp,values.tolist(),flush=True)


def fit(tag,dev,capture=True,code=CODE,factory=create,material=prepare,learner=Lesson,steps=STEPS):
    start=int(time.time())
    seed=int(tag[-1])
    model=factory(tag,dev,True)
    old,fixed=checksum(model.control),checksum(model.body)
    words,cards,data,stamp=material(seed,dev,steps)
    first=batch(words,cards,data[0])
    check=checks(model,first)
    tutor=learner(model,*first,capture=capture and dev=="cuda")
    signature=fingerprint((*first[0],first[1]))
    curve,rows=[],[]
    for step,item in enumerate(data,1):
        obs,y=first if step==1 else batch(words,cards,item)
        rows.append(tutor.update(obs,y))
        if step==1 or step%50==0:
            values=torch.stack(rows).cpu()
            assert torch.isfinite(values).all()
            ce,norm=values[:,:2].mean(0).tolist()
            n,m=[int(x) for x in values[:,2:].sum(0)]
            curve.append(dict(at=step,updates=len(rows),loss=ce,norm=norm,hits=n,total=m))
            rows=[]
            if step==1 or step%300==0:
                print(tag,step,n,m,round(ce,5),int(time.time())-start,flush=True)
    after=checksum(model.control)
    assert checksum(model.body)==fixed and old!=after
    folder=HOME/code
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(model.control.cpu().state_dict(),folder/(tag+".pt"))
    save(OUT/code/(tag+"_fit.json"),dict(tag=tag,practice=stamp,seed=seed,model=after,initial=old,
         body=fixed,updates=steps,batch=BATCH,parameters=size(model.control),check=check,
         first=signature,last=fingerprint((*obs,y)),curve=curve,started=start,ended=int(time.time())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["fit","smoke"])
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    cli.add_argument("--eager",action="store_true")
    opt=cli.parse_args()
    settings()
    if opt.action=="smoke":
        smoke(opt.device)
    else:
        for t in opt.jobs:
            assert t in {f+"PE"+s for f in "CG" for s in "123"}
            fit(t,opt.device,not opt.eager)
