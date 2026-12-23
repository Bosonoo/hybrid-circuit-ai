"""CUEBOOK. Shared code for small CPU authors. Only synthetic examples."""
from pathlib import Path
import sys
import os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecraft_fit as b
import cuebook_memory as m
import cuebook_gate as g
import cuebook_data as d
import cuebook_read as r
import seafold_wire as w

HOME=Path(__file__).resolve().parent
PLAN=("042e3440fa1183082a9a5b0b7548240215c4df7a0dbb498216a79333f1cb2422",
      "84d033ea007f61453c280fd4be2d5bda4dca1a62dcce415428d6ea4bb918a8cf",
      "a56bfa6245041f354fadfdcb9544e5df9894dde3f19ea1c408d0c29714bc4f8d")
SOURCES=("cuebook_run","cuebook_memory","cuebook_gate","cuebook_read","cuebook_data",
         "knotwork_cell","knotwork_cases","towline_cell","towline_cases","towliner_cases","stagecraft_fit")


def source():
    return {f:w.digest(HOME/(f+".py"))for f in SOURCES}


def folder(h,a,i):
    assert a in b.ACTORS and i in (1,2,3)
    return h/("v2cuebook"+a+str(i))


def controls(h,i,v):
    assert w.stamp(m.direct(v))==PLAN[i-1]
    model,log=m.rebuild(i,v)
    current=h/("v2knotwork"+str(i))
    reader=w.read(current/"recent.json")
    assert w.digest(current/"recent.npz")==reader["model"]and log["reader"]==reader["learned"]
    old=h/("v2footlightrorder"+str(i))
    assert w.digest(old/"result.json")==w.read(old/"restart.json")["result"]
    query=w.read(old/"result.json")["arms"]["recent_aligned"]
    assert query["query"]==log["mixtures"]and query["model"]==log["reader"]
    optic=[]
    for k in ("stand","mix","timing","test"):
        for a,age in zip(torch.from_numpy(v[k+"_x"]).float().split(36),torch.from_numpy(v[k+"_r"]).split(36),strict=True):
            net=model.net
            seen=net.initial(len(a))
            for t in a.unbind(1):seen=net.advance(seen,t)
            assert torch.equal(seen,net.hear(a))
            feature,mass=model.gather(a,age)
            assert torch.equal(seen[:,0],feature[:,:131])
            assert torch.equal(age,feature[:,131:])
            assert mass.shape==(len(a),4,131) and torch.allclose(mass.sum(-1),torch.ones_like(mass[:,:,0]))
            optic.append([g.key(feature),g.key(mass)])
    # Distinct synthetic ticks, no deleted query currents or hidden target influence.
    n=len(a)
    raw=torch.linspace(-1,1,n*4096).view(n,4096)
    first=torch.ones(n,dtype=torch.bool)
    z,gate,active=model.currents(raw,feature,mass,first,model.initial(n))
    dense=raw.clone()
    for side in range(2):
        dense.scatter_add_(1,model.table[0,side].expand(n,-1),active[:,0,side]*20.)
    torch.testing.assert_close(dense,z,rtol=1.e-5,atol=3.e-6)
    assert not model.commit(torch.zeros(n,dtype=torch.long),active).any()
    chosen=z.argmax(1)
    rest=model.commit(chosen,active)
    again=model.currents(raw,feature,mass,~first,rest)
    assert torch.isfinite(again[0]).all()
    assert torch.equal(again[0],model.currents(raw.clone(),feature.clone(),mass.clone(),~first,rest.clone())[0])
    out=dict(contacts=log["reader"],mixture=g.key(model.mixtures),weight=log["gate"],
             width=model.width,tails=model.length,stream=w.stamp(optic),samples=sum(m.GROUPS.values()),
             diff=float((dense-z).abs().max().detach()))
    print(i,"projection",out["width"],out["weight"],out["diff"],flush=True)
    return out


def run(h,a,i,phase):
    b.check(h)
    p=folder(h,a,i)
    pair,y,_,meta=d.lesson.generate(h,i)
    v=d.build(h,i,(pair[0],y))
    assert w.stamp(m.direct(v))==PLAN[i-1]
    if phase=="check":
        controls(h,i,v)
        return
    base=b.folder(h,a,i)
    net,cfg,fit=b.load(h,a,i)
    assert cfg["targets"]==meta
    scope=dict(actor=a,author=w.digest(base/"fit.json"),code=source(),stream=PLAN[i-1])
    if phase=="train":
        test=controls(h,i,v)
        g.train(p,net,torch.from_numpy(pair[0]).long(),torch.from_numpy(y).long(),i,v,scope)
        w.write(p/"checks.json",test)
    else:
        assert w.digest(base/"exam.json")and w.read(base/"replay.json")["proof"]==w.read(base/"exam.json")["proof"]
        assert phase in ("exam","replay")
        r.run(p,net,"cpu",scope,v,b.pack.prompts(h,i),phase,base)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
