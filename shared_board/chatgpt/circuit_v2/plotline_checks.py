"""Preflight the PLOTLINE transition. No inference from held trials."""
from pathlib import Path
import sys
import os
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import plotline_train as t
from plotline_train import cell,w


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
    values=torch.randn(n,2,48)
    sensed=v.new_zeros(n,l,48)
    sensed[:,6:10]=values[:,:1]
    sensed[:,14:18]=values[:,1:]
    full,p,_,last=net(v,x,voice,initial,sensed)
    assert torch.equal(p[:,6:10],p[:,6:7].expand(-1,4,-1))
    assert torch.equal(p[:,14:18],p[:,14:15].expand(-1,4,-1))
    assert not any(y.any() for y in last)and not p[:,:5].any()
    future=v.clone()
    future[:,11:]*=-1.
    text=x.clone()
    text[:,11:]=3
    other=sensed.clone()
    other[:,11:]*=-1.
    alt,plan,_,_=net(future,text,voice,initial,other)
    assert torch.equal(alt[:,:11],full[:,:11])and torch.equal(plan[:,:11],p[:,:11])
    # Exchange only the new electrical contact, from otherwise identical
    # states. A read must change the current but leave the slow trace alone.
    test,_,_,ending=net(v,x,voice,initial,sensed.flip(0))
    assert all(torch.equal(a,b) for a,b in zip(ending,last))
    assert torch.equal(test[:,:6],full[:,:6])and not torch.equal(test[:,6],full[:,6])
    state=initial
    one=[]
    up=[]
    for j in range(l):
        command=x[:,j:j+1]
        y,r,_,state=net(v[:,j:j+1],command,voice,state,sensed[:,j:j+1])
        voice=cell.speakers(command,voice)
        one.append(y)
        up.append(r)
    diff=max(float((torch.cat(q,1)-z).abs().max())for q,z in ((one,full),(up,p)))
    assert diff<.00001
    pre=net(v[:,:10],x[:,:10],torch.zeros(n,1),initial,sensed[:,:10])[-1]
    clean=(pre[0],pre[1].clone())
    clean[1][:,:96]=0.
    b=x[:,10:15]
    h=v[:,10:15]
    voice=torch.zeros(n,1)
    _,normal,gate,_=net(h,b,voice,pre,sensed[:,10:15])
    _,cleared,_,_=net(h,b,voice,clean,sensed[:,10:15])
    difference=normal[:,-1]-cleared[:,-1]
    remain=pre[1][:,:96]*(1.-gate[:,-2,:96].sigmoid())
    assert torch.allclose(difference[:,:96],remain,atol=1e-6,rtol=0.)
    assert not difference[:,96:].any()and bool(difference.any())
    assert w.flat(net)==expected
    return dict(program=expected,serial=diff,peak=float(difference.abs().max()),checks=7,
                words=w.stamp(x.tolist()),dims=sum(y.numel()for y in net.parameters()))


def samples(h,i):
    course=h/("v2chapbook"+str(i))
    meta=w.read(course/"deck.json")
    before=w.stamp([w.digest(course/k)for k in ("dialogue.i16","forks.i16")])
    x,y,v=t.raw(course,meta,"cpu")
    base=v[:,:4,0,0]
    cuts=v[:,:4,:2,7]
    # Locate the first changed piece from the spoken turns themselves,
    # not merely by testing a labelled position. These checks do not fit.
    at=torch.arange(x.size(2))[None,None,:]
    log=y[:,:4].gather(2,(base.unsqueeze(-1)+at).clamp_max(x.size(2)-1))
    for col,mask in enumerate((1,3)):
        diff=log.ne(log[:,torch.arange(4)^mask])
        assert diff.any(2).all()and diff.long().argmax(2).equal(cuts[:,:,col])
    probes=torch.zeros((4,768,4096),requires_grad=True)
    for arm in ("focus","contrast"):
        g,=torch.autograd.grad(t.critical(probes,y[0,:4],v[0,:4],arm),probes)
        assert torch.isfinite(g).all()and int(g.abs().sum(2).gt(0).sum())==8
        assert (g.sum(2).abs()<.00001).all()
        assert int(g.count_nonzero())==(16 if arm=="contrast"else 8*4096)
    return dict(seed=i,course=w.digest(course/"deck.json"),input=before,
                stories=4096,targets=int(cuts.numel()),forks=meta["forks"],words=meta["language"],tokens=meta["answers"])


@torch.no_grad()
def reach(root,i,a):
    p=root/f"v2plotline{i}"
    field=t.contact.load(p,a,"cpu")
    # Only practice inputs, including message transitions with different
    # piece counts and first-reply offsets. Never upload this cache.
    x,y,h=t.raw(p,w.read(p/"deck.json"),"cpu")
    x=x[:4].clone()
    cache=t.contact.record(field,x)
    fixed=0
    checked=0
    for j,rows in enumerate(x):
        n=j+1
        group,ends=t.contact.exercise(cache,rows,n,a)
        p=t.contact.order(n,4)
        fixed+=sum(int(k)==u for u,k in enumerate(p))
        altered=rows.clone()
        altered[:,31:]=71
        _,past=field.fold(rows[:,:31],field.initial(8))
        _,again=field.fold(altered[:,:31],field.initial(8))
        assert torch.equal(past,again)
        assert torch.equal(ends,cache[1][j])
        for b,row in enumerate(rows):
            here=int(row.eq(2).long().argmax())
            who=int(p[b])if a=="shuffled"and b<4 else b
            when=int(rows[who].eq(2).long().argmax())
            assert not group[b,:here].count_nonzero()
            assert group[b,here].abs().max()>0
            assert torch.equal(group[b,here],cache[0][j,who,when])
            # If there is another request it uses only its own sensed data.
            pos=row.eq(1).nonzero().flatten()
            if len(pos)>=2:
                start=int(pos[1])
                assert torch.equal(group[b,start:],cache[0][j,b,start:])
            checked+=1
        if a!="shuffled":assert torch.equal(group,cache[0][j])
        elif not p.equal(torch.arange(4)):assert not torch.equal(group,cache[0][j])
    path=root/f"v2plotline{i}"/("sample_"+a)
    q=w.read(path/"pre.json")
    z=w.read(path/"fit.json")
    assert z["updates"]==q["updates"][-2:] and z["witness"]==q["witness"]
    assert z["method"]==q["method"] and z["method"]["sample"]
    assert z["method"]["files"]==t.files() and w.flat(field)==z["method"]["contact"]["field"]
    assert w.digest(path/"active.f32")==z["trained"]
    assert min(k["grad"][-1]for k in q["updates"])>0
    return dict(fixed=fixed,rows=checked,error=cache[2],field=w.flat(field),training=w.digest(path/"fit.json"))


def check(h,i):
    assert not sys.flags.optimize and sys.flags.isolated
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and 1<=i<=3
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=dict(paths={a:causal(a)for a in cell.ARMS},code=t.files(),supervision=[samples(h,k)for k in (1,2,3)],
           trials={a:reach(h,i,a)for a in cell.ARMS})
    assert len({k["program"]for k in z["paths"].values()})==1
    print("test",z["paths"]["linked"]["serial"],z["paths"]["linked"]["dims"],
          [q["targets"]for q in z["supervision"]],[q["error"]for q in z["trials"].values()],flush=True)
    p=h/f"v2plotline{i}"/"causal.json"
    if p.exists():assert w.read(p)==z
    else:w.write(p,z)


if __name__=="__main__":check(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
