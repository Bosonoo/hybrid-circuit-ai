"""Verify affine dynamics and prove training causality and visit boundaries."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import argparse
import math
import json
import time
import torch
import torch.nn.functional as F

from book_scan import scan
from book_cell import make,count
from book_stream import train_cost,Edition,CODE,ANSWER,GROUPS


def validate_scan(device):
    torch.manual_seed(1029)
    records=[]
    for n,t,c in [(3,16,64),(2,96,256),(16,256,256)]:
        shape=(n,t,c)
        a=(torch.rand(shape,device=device)*.2+.8)
        a[:,3]=0
        a[:,-3,:7]=0
        b=torch.randn(shape,device=device)*(1-a)
        v=torch.randn(n,c,device=device)
        w=torch.randn(shape,device=device)
        inputs=tuple(s.requires_grad_() for s in (a,b,v))
        def test(fast):
            y=scan(*inputs,fast=fast)
            return [y,*torch.autograd.grad(y,inputs,w)]
        ref=test(False)
        new=test(True)
        delta=[float((x-y).abs().max().detach()) for x,y in zip(new,ref)]
        assert max(delta)<1.e-4,delta
        records.append(delta)
    return records


@torch.no_grad()
def integrity(net,device):
    net.eval()
    torch.manual_seed(178)
    seq=torch.randint(8,4096,(2,64),device=device)
    seq[:,0]=seq[:,32]=0
    alt=seq.clone()
    alt[:,1:32]=53
    full,st=net(seq)
    blank,st_blank=net(alt)
    assert torch.equal(blank[:,32:],full[:,32:])
    alt=seq.clone()
    alt[:,33:]=69
    assert torch.equal(net(alt)[0][:,:33],full[:,:33])
    chunk=None
    parts=[]
    for v in seq.split([7,9,17,31],1):
        y,chunk=net(v,chunk)
        parts.append(y)
    drift=float((full-torch.cat(parts,1)).abs().max())
    assert drift<1.e-4,drift
    return drift


def trial(root,device,kind,steps):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    if device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    checks=validate_scan(device)
    model=make(kind).to(device)
    drift=integrity(model,device)
    data=Edition(root,device,1)
    assert all(torch.all(x>=0) for x in data.dev.values())
    batch=data.batch(0,256)
    assert torch.equal(batch[:,256],data.batch(1,256)[:,0])
    assert (batch[:,0]==0).all()
    assert torch.equal(((batch^ANSWER)&CODE),batch&CODE)
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=device=="cuda")
    losses=[]
    times=[]
    grads=[]
    for j in range(steps):
        begin=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
            out,_=model((batch[:,:-1]&CODE).long())
        loss=train_cost(out,batch[:,1:])
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        grads.append(g.item())
        times.append(time.perf_counter()-begin)
    assert losses[-1]<losses[0]
    return dict(steps=steps,count=count(model),drift=drift,scan=checks,losses=losses,
                gradients=grads,seconds=times,training_ids=data.mark,streams=len(batch),
                rate=4096*(len(times)-1)/sum(times[1:]))


def links(device):
    """A neutral expansion must not change any established voltage or choice."""
    from book_train import setup
    setup(device,1)
    origin=make().to(device)
    torch.manual_seed(1)
    expanded=make("live").to(device)
    torch.manual_seed(1)
    cut=make("trace").to(device)
    assert count(expanded)==count(cut) and count(expanded)<1.05*count(origin)
    seq=torch.randint(8,4096,(2,65),device=device)
    seq[:,0]=seq[:,32]=0
    source=seq[:,:-1]
    with torch.no_grad():
        y0,p0=origin(source)
        y,p=expanded(source)
        assert torch.equal(y0,y) and torch.equal(y,cut(source)[0])
        assert all(torch.equal(u,w) for t,q in zip(p,p0) for u,w in zip(t[:2],q))
        units=sum(t[-1].size(-1) for t in p)
        assert units==6144
        assert all(torch.equal(v,w) for v,w in zip(expanded.parameters(),cut.parameters(),strict=True))
    opt=torch.optim.AdamW(expanded.parameters(),lr=.001)
    gradients=[]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out,state=expanded(source)
        train_cost(out,seq[:,1:]).backward()
        grad=[sum(float(getattr(m,k).weight.grad.norm()) for m in expanded.fields)
              for k in ("contacts","pins")]
        assert all(math.isfinite(g) for g in grad) and grad[1]>0 and (grad[0]>0)==(step==1)
        gradients.append(grad)
        opt.step()
    drift=integrity(expanded,device)
    cut.load_state_dict(expanded.state_dict())
    with torch.no_grad():
        new,live=expanded(source)
        magnitudes=[float(t[-1].abs().max()) for t in live]
        assert max(magnitudes)<=1.000001
        perturb=tuple((v,l,-m) for v,l,m in live)
        altered=expanded(source[:,1:2],perturb)[0]
        preserved=expanded(source[:,1:2],live)[0]
        diff=float((altered-preserved).abs().max())
        assert diff>0
        assert torch.equal(cut(source[:,1:2],live)[0],cut(source[:,1:2],perturb)[0])
        assert torch.equal(new[:,0],cut(source)[0][:,0])
    return dict(parameters=count(expanded),original=count(origin),neutral=0.,same_predictions=y.numel()//4096,
                units=units,drift=drift,maximum=max(magnitudes),gradients=gradients,effect=diff)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cuda","cpu"),required=True)
    p.add_argument("--steps",type=int,default=5)
    p.add_argument("--kind",default="rail")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    record=links(opts.device) if opts.kind=="links" else trial(opts.data,opts.device,opts.kind,opts.steps)
    if opts.out:
        with opts.out.open("x") as f:
            json.dump(record,f,allow_nan=False)
    print(json.dumps(record,allow_nan=False),flush=True)
