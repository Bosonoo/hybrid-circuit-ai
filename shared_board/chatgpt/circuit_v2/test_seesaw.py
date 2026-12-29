"""Check scoring on counterbalanced artificial decisions, no weights and no measured scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seesaw_counts as p
from livery_counts import masks,decoded
from vocative_counts import added
from seesaw_fit import cell,tap,torch,setup,ALL,ARMS,fingerprint
from vocative_cell import fresh
import seesaw_report


def paired():
    assert set(p.ARMS)==set(ALL)and len(ARMS)==4
    assert tuple(tap(t)for t in ALL)==("sweep",)*3+("middle",)*3
    torch.manual_seed(2)
    h=torch.randn(3,8,48,dtype=torch.float64)
    z=torch.randn_like(h)
    w=torch.randn(3,8,1,dtype=h.dtype).softmax(1)
    d=cell.combine(h,z,w,True)
    exact=(w[:,:,None]*w[:,None]*(h[:,:,None]-h[:,None])*(z[:,:,None]-z[:,None])).sum((1,2))/2.
    assert torch.allclose(d,exact,atol=1e-12,rtol=0)
    assert torch.allclose(d,cell.combine(h+3,z-8,w,True),atol=1e-12,rtol=0)
    assert not torch.allclose(d,cell.combine(h+3,z-8,w,False))
    valid=torch.arange(16)[None]<torch.tensor([4,12,16,1])[:,None]
    x=torch.randn(4,16,136)
    x[:,:,36:38]=0
    x[:,3::5,36]=1
    y=x.clone()
    y[~valid]=-19.
    old=fingerprint(fresh(1).state_dict())
    for arm in ARMS:
        net=cell.create(1,arm)
        assert old==fingerprint(net.state_dict())
        head=[]
        h0=net.intent.register_forward_pre_hook(lambda model,args:head.append(args[0].detach()))
        a=net((x,None,valid))[0]
        assert torch.equal(a,net((y,None,valid))[0])
        assert torch.isfinite(a).all()and torch.allclose(a.exp().sum(1),torch.ones(4))
        for i,n in enumerate(valid.sum(1)):
            b=net((x[i:i+1,:n],None,valid[i:i+1,:n]))[0]
            assert torch.allclose(a[i],b[0],atol=1.e-6,rtol=0.)
        assert head[0][:,:48].abs().max()<=1.000001 and head[0][:,48:].abs().max()<=4.000001
        h0.remove()
        (-a[:,0].mean()).backward()
        assert all(t.grad is None or torch.isfinite(t.grad).all()for t in net.parameters())
        for part in (net.local,net.select,net.intent):assert part.weight.grad.abs().sum()>0
    print("SEESAW pair identity, offsets, initialization, padding, batches and gradients checked",flush=True)


def artificial(n,error=False):
    columns=[]
    for pos in range(4):
        y=pos%2
        col=[]
        for j in range(24):
            if j<n:z=y
            else:z=0 if error else 1
            col.append([z,100,100 if z==0 else -100])
        columns.append(col)
    return dict(readout=p.pin(columns),**masks(columns),**{f"{u}_{v}_{k}":e for u,r in enumerate(columns)
                for v,b in enumerate(r)for k,e in enumerate(b)})


def test(i):
    u,v=artificial(12),artificial(12,True)
    a,b=[dict(messages="m",**x)for x in (u,v)]
    assert added([a],[b])==24 and added([b],[a])==0
    assert decoded(a)["specific"]==decoded(b)["specific"]==4095
    good=artificial(24)
    course=p.old.manifest(i)
    held=[];seen=[];styles=[]
    for arm in p.ARMS:
        for step in p.STATES:
            late=arm=="middlecov"and step==4096
            for j,r in enumerate(course["practice"]):
                seen.append(dict(arm=arm,step=step,messages=r["messages"],j=j,a=0,b=1,c=0,d=1))
            for name in p.old.CROSS[1:]:
                for f in p.old.STYLES:
                    key=p.pin([x["messages"]for x in course[name]if x["family"]==f])
                    held.append(dict(arm=arm,step=step,scenario=name,family=f,messages=key,
                               **(good if late else u)))
        for (f,sep,m),label in zip(p.deck.KEYS,p.deck.manifest(),strict=True):
            styles.append(dict(arm=arm,frame=f,separator=sep,pair=m,messages=label,**good))
    z=dict(practice=seen,items=held,phrases=styles)
    def gate():
        return [r for r in p.assess(i,z)[1]if r["eligible"]]
    best,=gate()
    assert best["arm"]=="middlecov"and best["gain"]==12 and best["ordering"]==24 and best["minimum"]==144
    a=[r for r in held if r["step"]==4096 and r["arm"]=="middlecov"and
       r["scenario"]=="held"and r["family"]=="choice"][0]
    a.update(artificial(23,True))
    assert not gate()
    a.update(good)
    styles[-1].update(artificial(23,True))
    assert not gate()
    print("SEESAW",i,"synthetic gates checked",flush=True)


if __name__=="__main__":
    assert not sys.flags.optimize
    setup()
    paired()
    test(1)
