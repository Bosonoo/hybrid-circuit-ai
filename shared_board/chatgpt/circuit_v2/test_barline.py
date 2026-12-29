"""Check scoring on counterbalanced artificial decisions, no weights and no measured scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barline_counts as p
from livery_counts import masks,decoded
from vocative_counts import added
from barline_fit import centres,tap,torch,setup,ALL,ARMS,fresh
import barline_report


def paired():
    assert set(p.ARMS)==set(ALL)and len(ARMS)==4
    y=torch.arange(32)%2
    logits=torch.zeros(32,4)
    logits[2::4,0]=torch.arange(1,9,dtype=torch.float)
    logits[3::4,0]=-logits[2::4,0]
    logits.requires_grad_()
    a=centres(logits,y,False)
    b=centres(logits,y,True)
    assert not a.abs().sum()and b.tolist()==[-3.5]+[.5]*7
    b.square().mean().backward()
    assert logits.grad[2::4,0].abs().min()>0 and not logits.grad[0::4].abs().sum()
    assert not logits.grad[1::4].abs().sum()
    assert sum(x.numel()for x in fresh(1).parameters())==7047
    assert tuple(tap(t)for t in ALL)==("sweep",)*3+("middle",)*3
    print("BARLINE paired loss and gradients checked",flush=True)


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
            late=arm=="middlepair"and step==4096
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
    assert best["arm"]=="middlepair"and best["gain"]==12 and best["ordering"]==24 and best["minimum"]==144
    a=[r for r in held if r["step"]==4096 and r["arm"]=="middlepair"and
       r["scenario"]=="held"and r["family"]=="choice"][0]
    a.update(artificial(23,True))
    assert not gate()
    a.update(good)
    styles[-1].update(artificial(23,True))
    assert not gate()
    print("BARLINE",i,"synthetic gates checked",flush=True)


if __name__=="__main__":
    assert not sys.flags.optimize
    setup()
    paired()
    test(1)
