"""R3X. Learn from the final card or refusal, including a delayed second cue."""
import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap import CODE,create,TAGS,ListenerX,Packet,beat,think,HOME,OUT,checksum
from overlap_world import prepare,batch,STEPS,BATCH,fingerprint
from exchange_train import Practice,settings,size,save


class Tutor(Practice):
    def __init__(self,model,example,answers,capture):
        packet,delay=example
        self.delay=delay.clone()
        super().__init__(model,packet,answers,capture)

    def update(self,example,answers):
        self.delay.copy_(example[1])
        return super().update(example[0],answers)

    def differentiate(self):
        self.optimizer.zero_grad(set_to_none=True)
        out=self.net.lesson(self.inputs,self.delay)
        loss=F.cross_entropy(out.point/4.,self.targets)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.net.control.parameters(),2.)
        hits=out.point.detach().argmax(-1)==self.targets
        unknown=self.targets==3
        self.row=torch.stack((loss.detach(),grad,hits.sum(),(hits&unknown).sum(),unknown.sum()))


@torch.no_grad()
def check(model,example):
    (packet,delay),target=example
    assert set(target.tolist())<=set(range(4))
    assert set(delay.tolist())=={0,1}
    a=model.observe(packet,delay=delay)
    st=None
    for t,items in enumerate(zip(*(v.split(1,1) for v in packet),strict=True)):
        st=model.observe(Packet(*items),st)
        if t==packet.tail.size(1)-3:
            st=st._replace(charge=torch.where(delay[:,None,None].bool(),beat(st).charge,st.charge))
    fields=lambda u:(*u.sensory,*u[1:])
    error=max(float((u-v).abs().max()) for u,v in zip(fields(a),fields(st),strict=True))
    assert error<.002,error
    assert st.charge.min()>=0 and st.charge.sum(-1).max()<=1.0001
    assert st.conductance.min()>=0 and st.conductance.sum(-1).max()<=1.0001
    q=think(a,32)
    assert torch.equal(a.conductance,q.conductance)
    drift=float((a.charge.sum(-1)-q.charge.sum(-1)).abs().max())
    assert drift<1.e-4 and q.charge.min()>=0
    return dict(replay=error,drift=drift)


def smoke(dev,factory=create,material=prepare,unit=ListenerX):
    torch.manual_seed(176871)
    widths=[size(unit(a)) for a in "CG"]
    assert max(widths)<1.01*min(widths)
    book,screen,study,key=material(1,dev,2)
    sample=batch(book,screen,study[0])
    print(key,widths,flush=True)
    for tag in TAGS[:2]:
        net=factory(tag,dev,True)
        status=check(net,sample)
        before,original=checksum(net.control),checksum(net.body)
        tutor=Tutor(net,*sample,capture=dev=="cuda")
        value=tutor.update(*sample)
        assert torch.isfinite(value).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.control.parameters())
        assert all(p.grad is None for p in net.body.parameters())
        assert original==checksum(net.body) and before!=checksum(net.control)
        print(tag,status,value.tolist(),flush=True)


def signature(example):
    (packet,delay),y=example
    return fingerprint((*packet,delay,y))


def fit(tag,dev,capture=True,code=CODE,factory=create,material=prepare,steps=STEPS):
    start=int(time.time())
    seed=int(tag[-1])
    model=factory(tag,dev,True)
    old,fixed=checksum(model.control),checksum(model.body)
    book,cards,data,stamp=material(seed,dev,steps)
    first=batch(book,cards,data[0])
    checkup=check(model,first)
    tutor=Tutor(model,*first,capture=capture and dev=="cuda")
    curve,rows=[],[]
    for step,item in enumerate(data,1):
        example=first if step==1 else batch(book,cards,item)
        rows.append(tutor.update(*example))
        if step==1 or step%50==0:
            values=torch.stack(rows).cpu()
            assert torch.isfinite(values).all()
            ce,norm=values[:,:2].mean(0).tolist()
            n,u,m=[int(x) for x in values[:,2:].sum(0)]
            curve.append(dict(at=step,updates=len(rows),loss=ce,norm=norm,hits=n,total=len(rows)*BATCH,
                              refused=u,ambiguous=m))
            rows=[]
            if step==1 or step%400==0:
                print(tag,step,n,u,m,round(ce,5),int(time.time())-start,flush=True)
    after=checksum(model.control)
    assert checksum(model.body)==fixed and old!=after
    path=HOME/code
    path.mkdir(parents=True,exist_ok=True)
    torch.save(model.control.cpu().state_dict(),path/(tag+".pt"))
    save(OUT/code/(tag+"_fit.json"),dict(tag=tag,practice=stamp,seed=seed,model=after,initial=old,
         body=fixed,updates=steps,batch=BATCH,parameters=size(model.control),check=checkup,
         first=signature(first),last=signature(example),curve=curve,started=start,ended=int(time.time())))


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
        for tag in opt.jobs:
            fit(tag,opt.device,not opt.eager)
