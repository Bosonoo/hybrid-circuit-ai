"""Preflight the MARBLING transition. No inference from held trials."""
from pathlib import Path
import sys
import os
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import marbling_train as t
from marbling_train import cell,w


@torch.no_grad()
def causal(a):
    torch.manual_seed(198127)
    net=cell.Advance(640,a)
    # Make the initially neutral output observable without fitting.
    net.returning.weight.normal_(0,.02)
    expected=w.flat(net)
    x=torch.tensor([[0,1,81,92,75,3,2,111,236,3,1,29,31,3,2,76,322,3,0],
                    [0,1,53,53,16,3,2,28,134,3,1,17,91,3,2,23,29,3,0]])
    n,l=x.shape
    v=torch.randn(n,l,640)
    initial=(torch.rand(n,cell.D),torch.rand(n,cell.D))
    voice=torch.zeros(n,1)
    full,p,_,last=net(v,x,voice,initial)
    assert torch.equal(p[:,5:13],p[:,5:6].expand(-1,8,-1))
    assert torch.equal(p[:,13:18],p[:,13:14].expand(-1,5,-1))
    assert not any(y.any() for y in last)and not p[:,:5].any()
    # Change every future activity and token, and check the entire prefix.
    future=v.clone()
    future[:,11:]*=-1.
    text=x.clone()
    text[:,11:]=3
    alt,plan,_,_=net(future,text,voice,initial)
    assert torch.equal(alt[:,:11],full[:,:11])and torch.equal(plan[:,:11],p[:,:11])
    state=initial
    one=[]
    up=[]
    for j in range(l):
        command=x[:,j:j+1]
        y,r,_,state=net(v[:,j:j+1],command,voice,state)
        voice=cell.speakers(command,voice)
        one.append(y)
        up.append(r)
    diff=max(float((torch.cat(q,1)-z).abs().max())for q,z in ((one,full),(up,p)))
    assert diff<.00001
    # Erasure must alter only the retained components.
    pre=net(v[:,:10],x[:,:10],torch.zeros(n,1),initial)[-1]
    clean=(pre[0],pre[1].clone())
    clean[1][:,:96]=0.
    b=x[:,10:15]
    h=v[:,10:15]
    voice=torch.zeros(n,1)
    _,normal,gate,_=net(h,b,voice,pre)
    _,cleared,_,_=net(h,b,voice,clean)
    difference=normal[:,-1]-cleared[:,-1]
    remain=pre[1][:,:96]*(1.-gate[:,-2,:96].sigmoid())
    assert torch.allclose(difference[:,:96],remain,atol=1e-6,rtol=0.)
    assert not difference[:,96:].any()and bool(difference.any())
    assert w.flat(net)==expected
    return dict(program=expected,serial=diff,peak=float(difference.abs().max()),checks=6,
                words=w.stamp(x.tolist()),dims=sum(y.numel()for y in net.parameters()))


def samples(h,i):
    course=h/("v2marbling"+str(i))
    meta=w.read(course/"deck.json")
    assert t.SIZE==1024 and t.BATCH==8 and t.LENGTH==768
    x,y,hint=t.raw(course,meta,"cpu")
    # Inputs remain exactly the same after assembling all targets.
    before=w.stamp([w.digest(course/k)for k in ("dialogue.i16","forecast.i16")])
    copy=x.clone()
    assert x.shape==y.shape==(1024,8,768)
    # Boundaries, chronological targets and permutation proof over every story.
    pos=hint[:,:4,:,5]
    assert (x[:,:4].gather(2,pos[:,:,1:])>=8).all()
    assert (x[:,:4].gather(2,pos[:,:,:1])==2).all()
    assert hint[:,:4,:,6:9].eq(hint[:,:4,:1,1:4]).all()
    assert hint[:,:4,1:,9].eq(hint[:,:4,1:2,9]).all()
    assert hint[:,:4,2:,10].eq(hint[:,:4,2:3,10]).all()
    diff=[]
    for b in hint:
        a=t.targets(b,"future",4)
        c=t.targets(b,"crossed",4)
        assert a.equal(t.targets(b,"plain",4))
        assert a.ge(0).equal(c.ge(0))
        assert a.equal(c.roll(-1,0))
        assert a[1:,-1,3:].ne(a[:-1,-1,3:]).all()
        assert c[:,-1,3:].ne(a[:,-1,3:]).all()
        diff.append((a!=c).sum((0,1)))
    assert x.equal(copy)
    return dict(seed=i,course=w.digest(course/"deck.json"),input=before,
                stories=4096,different=torch.stack(diff).sum(0).tolist(),
                targets=int(hint[:,:,:,6:].ge(0).sum()),words=meta["language"],tokens=meta["answers"])


def check(h):
    assert not sys.flags.optimize and sys.flags.isolated
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=dict(paths={a:causal(a) for a in cell.ARMS},code=t.files(),supervision=[samples(h,i)for i in (1,2,3)])
    assert len({r["program"]for r in z["paths"].values()})==1
    print("test",z["paths"]["future"]["serial"],z["paths"]["future"]["dims"],
          [q["targets"]for q in z["supervision"]],flush=True)
    p=h/"v2marbling1"/"causal.json"
    if p.exists():assert w.read(p)==z
    else:w.write(p,z)


if __name__=="__main__":check(Path(sys.argv[1]).resolve())
