"""FIRSTTELL. Fit only the original return on two ways of using identical practice."""
from pathlib import Path
from time import monotonic
import sys,math
from collections import Counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import firsttell_collect as t
from firsttell_collect import parent,b,c,w,data,fit,cases

STEPS=512
RATE=.0015


def plan(i):
    g=torch.Generator().manual_seed(932141+i)
    seq=sum((torch.randperm(cases.N,generator=g).tolist()for _ in range(16)),[])
    assert len(seq)==STEPS and set(Counter(seq).values())=={16}
    return seq


def target(h,i,k):
    assert k in cases.TYPE
    site=t.site(h,i)/k
    site.mkdir(exist_ok=True)
    return site


def prepare(h,i,k):
    base=t.site(h,i)
    rec=base/"collect.json"
    z=w.read(rec)["proof"]
    assert z["files"]==t.scripts()and z["policy"]["seed"]==i
    assert len(z["batches"])==cases.N
    course="reverse"if k=="reverse"else"forward"
    arm=cases.TYPE[k]
    old=b.root(h,i,arm)
    first=w.read(old/"pre.json")["proof"]
    final=w.read(old/"fit.json")["proof"]
    assert final["plan"]==first["plan"] and first["restart"]==final["restart"]
    assert first["trace"][100:]==final["trace"][:10]
    assert final["origin"]==w.digest(old/"pre.json")
    assert final["plan"]["arm"]==arm and final["plan"]["seed"]==i
    assert final["plan"]["scripts"]==b.scripts()
    assert w.digest(b.root(h,i)/"check.json")==z["policy"]["check"]==final["plan"]["checked"]
    layer=c.create(i,arm,torch.tensor(z["cols"],dtype=torch.long))
    assert w.flat(layer)==final["plan"]["entry"]
    w.load_flat(old/"extra.f32",layer,layer.count,final["trained"])
    if arm=="twice":assert w.flat(layer)==z["policy"]["head"]
    trace=[]
    for j,info in enumerate(z["batches"]):
        proof=info[course]
        npz=base/(course+"_%02d.npz"%j)
        assert proof["file"]==w.digest(npz)and j==info["batch"]
        with np.load(npz,allow_pickle=False)as f:
            r={s:torch.from_numpy(f[s])for s in t.COLUMNS}
        assert all(parent.freeze(x)==proof["traces"][s]for s,x in r.items())
        assert abs(float(r["scale"].sum())-1)<1e-5
        assert len(r["y"])==proof["replies"]and r["hint"].shape==(48,3)
        trace.append(t.make_batch(r))
    order=plan(i)
    spec=dict(seed=i,method=k,arm=arm,course=course,features=w.digest(rec),author=z["policy"]["parent"],
              old=w.digest(old/"fit.json"),start=w.flat(layer),params=layer.count,source=w.digest(Path(__file__)),
              rate=RATE,steps=STEPS,order=w.stamp(order),rows=sum(v[course]["tape"]for v in z["batches"]))
    with torch.no_grad():
        batch=trace[0]
        y,read=b.adjust(layer,None,batch)
        if arm=="twice":
            assert parent.freeze(y)==z["batches"][0][course]["audit"]["baseline"]
        x,pos,idx,signal,fresh,g,hint=batch
        changed=dict(x,y=x["y"].roll(4))
        probe,r=b.adjust(layer,None,(changed,pos,idx,signal,fresh,g.roll(2),hint.roll(2,0)))
        assert torch.equal(y,probe)and torch.equal(r,read)
        perturb=signal.clone()
        perturb[pos%4==2]*=-1
        q,_=b.adjust(layer,None,(x,pos,idx,perturb,fresh,g,hint))
        earlier=pos[idx]%4<2
        assert torch.equal(y[earlier],q[earlier])
        if k=="once":
            shifted=signal.clone()
            shifted[:,c.DRAWS:]=.25
            assert torch.equal(y,b.adjust(layer,None,(x,pos,idx,shifted,fresh,g,hint))[0])
        spec.update(parity=1,causal=1,labels=1,base=parent.freeze(y))
    return layer,trace,order,spec


def main(h,i,k,phase):
    start=monotonic()
    data.check(h)
    assert phase in ("pre","fit")
    site=target(h,i,k)
    goal=site/(phase+".json")
    assert not goal.exists()
    layer,rows,order,spec=prepare(h,i,k)
    layer.train().requires_grad_(True)
    opt=torch.optim.Adam(layer.parameters(),lr=RATE,fused=False,foreach=False)
    resume=phase=="fit"
    point=site/"point100.pt"
    result=dict(spec=spec,trace=[])
    if resume:
        first=w.read(site/"pre.json")["proof"]
        assert spec==first["spec"] and first["point"]==w.digest(point)
        state=torch.load(point,weights_only=True,map_location="cpu")
        assert state["spec"]==spec
        layer.load_state_dict(state["layer"],strict=True)
        opt.load_state_dict(state["opt"])
        assert w.flat(layer)==first["anchor"]
    begin=monotonic()
    for j in range(100 if resume else 0,STEPS if resume else 110):
        batch=order[j]
        values=b.update(layer,None,rows[batch],opt)
        assert all(math.isfinite(x)for x in values)
        result["trace"].append(dict(step=j+1,batch=batch,values=values))
        if (j+1)in (1,100,110,256,512):
            print("FIRSTTELL",i,k,j+1,values[0],values[5],round(monotonic()-begin,1),flush=True)
        if j==0:assert values[1]>0 and values[5]>0
        if j==99:
            result["anchor"]=w.flat(layer)
            result["point"]=b.weights(point,dict(spec=spec,layer=layer.state_dict(),opt=opt.state_dict()))
        if j==109:
            result["restart"]=w.flat(layer)
            if resume:assert result["restart"]==first["restart"]and result["trace"]==first["trace"][100:]
    if resume:
        result.update(origin=w.digest(site/"pre.json"),trained=w.flat(layer))
        assert result["trained"]!=spec["start"]
        fit.save(site/"extra.f32",fit.native_bytes(layer))
        assert w.digest(site/"extra.f32")==result["trained"]
    fit.write(goal,dict(proof=result,seconds=monotonic()-begin,elapsed=monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
