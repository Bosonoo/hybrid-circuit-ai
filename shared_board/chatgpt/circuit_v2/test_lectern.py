"""Check scoring on counterbalanced artificial decisions, no weights and no measured scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lectern_counts as p
from livery_counts import masks,decoded
from vocative_counts import added
from lectern_fit import cell,tap,torch,setup,ALL,ARMS,fingerprint
from vocative_cell import fresh
import lectern_report


def paired():
    import lectern_fit as course
    import lectern_signals as cache
    import lectern_run as tryout
    assert set(p.ARMS)==set(ALL) and len(ARMS)==4 and all(tap(a)=="middle"for a in ALL)
    for i in (1,2,3):
        for k in range(128):
            for w in range(2):
                lens,labels,slots,mask=tag=course.examples(i,k,w)
                valid=torch.arange(mask.size(2))[None,:]<lens[:,None]
                scores=torch.zeros_like(valid,dtype=torch.float32)
                scores[slots]=mask[:,0].float()*7.-mask[:,1].float()*7.
                scores=scores.masked_fill(~valid,-1.e4).requires_grad_(True)
                a,b,c=[course.supervise(s,scores,valid,labels,tag)for s in ARMS[1:]]
                assert b<a<c and torch.allclose(a,.5*(b+c))
                assert torch.equal(labels[slots],torch.arange(16)%2)
                if k<2:
                    b.backward()
                    g=scores.grad
                    assert not g[~valid].count_nonzero()
                    assert not g.view(8,4,-1)[:,:2].count_nonzero()
                    assert g[slots][mask[:,0]].max()<0
                    assert g[slots][mask[:,1]].min()>0
    # An ordinary policy call takes neither spans nor teacher.
    net=cell.create(1,"middlecov")
    assert fingerprint(net.state_dict())==fingerprint(fresh(1).state_dict())
    x=torch.randn(32,len(valid[0]),136)
    chosen,rank,_=net((x,None,valid))
    assert torch.allclose(chosen.exp().sum(1),torch.ones(32))
    before=chosen.clone()
    extra=course.supervise("middlelive",rank,valid,labels,tag)
    extra.backward()
    assert torch.equal(net((x,None,valid))[0],before)
    for layer in (net.local,net.select):assert layer.weight.grad.abs().sum()>0
    assert net.intent.weight.grad is None
    print("LECTERN, labels and training-only attention verified",flush=True)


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
            late=arm=="middlelive"and step==4096
            for j,r in enumerate(course["practice"]):
                seen.append(dict(arm=arm,step=step,messages=r["messages"],j=j,a=0,b=1,c=0,d=1))
            for name in p.old.CROSS[1:]:
                for f in p.old.STYLES:
                    key=p.pin([x["messages"]for x in course[name]if x["family"]==f])
                    held.append(dict(arm=arm,step=step,scenario=name,family=f,messages=key,
                               **(good if late else u)))
        for (f,sep,m),label in zip(p.deck.KEYS,p.deck.manifest(),strict=True):
            data=good if arm=="middlelive"or sep=="comma"or f not in ("keep","retain")else u
            styles.append(dict(arm=arm,frame=f,separator=sep,pair=m,messages=label,**data))
    z=dict(practice=seen,items=held,phrases=styles)
    def gate():
        return [r for r in p.assess(i,z)[1]if r["eligible"]]
    best,=gate()
    assert best["arm"]=="middlelive"and best["gain"]==12 and best["ordering"]==24 and best["minimum"]==144
    a=[r for r in held if r["step"]==4096 and r["arm"]=="middlelive"and
       r["scenario"]=="held"and r["family"]=="choice"][0]
    a.update(artificial(23,True))
    assert not gate()
    a.update(good)
    [x for x in styles if x["arm"]=="middlelive"][-1].update(artificial(23,True))
    assert not gate()
    print("LECTERN",i,"synthetic gates checked",flush=True)


if __name__=="__main__":
    assert not sys.flags.optimize
    setup()
    paired()
    test(1)
