"""SOURCEVIEWR. Change practice while keeping the same decision and lens."""
from pathlib import Path
import os
import sys
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourceview_fit as old
import sourceviewr_collect as live
from sourceviewr_collect import directory as home,examples,c,data,w,fit,freeze
from sourceview_fit import train_one,resolve,openings,BATCH,EPOCHS,RATE


def scripts():
    return {**old.scripts(),**live.scripts(),"sourceviewr_fit":w.digest(Path(__file__))}


def lesson(h,i):
    p=home(h,i)
    check=w.read(p/"collect.json")["proof"]
    assert check==w.read(p/"verify.json")["proof"]and check["seed"]==i
    assert check["files"]==live.scripts() and check["visits"]==w.stamp(list(examples.wording(i)))
    fresh=[]
    for j in range(8):
        metadata=check["parts"][str(j)]
        path=p/f"lesson{j}.f32"
        assert w.digest(path)==metadata["file"]
        for mode in ("collect","verify"):
            assert w.read(p/f"{mode}_{j}.json")["proof"]==metadata
        z=torch.from_numpy(np.fromfile(path,dtype="<f4").reshape(96,c.D+1))
        for k,b in enumerate(z.split(12)):
            item=metadata["views"][str(k)]
            assert freeze(b[:,:-1])==item["receipt"]["contact"]
            assert b[:,-1].long().tolist()==item["missing"]
        fresh.append(z)
    z=torch.cat(fresh)
    (x,y,bad),meta=old.activity(h,i)
    parent=old.home(h,i)
    original=w.read(parent/"fit.json")["proof"]
    assert original==w.read(parent/"repeat.json")["proof"]
    assert all(original["spec"][k]==v for k,v in meta.items())
    rng=torch.Generator().manual_seed(195100+i)
    plain=torch.nonzero(y==0).flatten()[torch.randperm(int((y==0).sum()),generator=rng)[:2240]]
    take=torch.cat((plain,torch.nonzero(y==1).flatten()))
    assert len(take)==3200 and len(set(take.tolist()))==3200
    X,Y,Z=x[take],y[take],bad[take]
    altered=[]
    for g,lines in enumerate((examples.ORDINARY,examples.FACT)):
        ids=torch.nonzero(Y==g).flatten()[::2]
        idx=torch.randint(len(lines),(len(ids),),generator=rng)
        X[ids,:512]=c.meaning([lines[q]for q in idx.tolist()])
        altered.append(freeze(idx))
    X=torch.cat((X,z[:,:-1]))
    Y=torch.cat((Y,torch.full((len(z),),2)))
    Z=torch.cat((Z,z[:,-1]))
    assert X.shape==(3968,c.D)and torch.isfinite(X).all()
    meta.update(script=scripts(),turns=torch.bincount(Y).tolist(),taught=freeze(take),reworded=altered,
           errors=torch.bincount(Y[Z.bool()],minlength=3).tolist(),values=[freeze(v)for v in (X,Y,Z)],
           prior=w.digest(parent/"repeat.json"),generated=w.digest(p/"collect.json"),checked=w.digest(p/"verify.json"))
    return (X,Y,Z),meta


def disjoint(i):
    # The source deck is also hashed by the collection run. Its separate
    # synthetic location lesson failed the original disjointness check.
    # Replace one practice onset here and keep held cases untouched.
    from sourceviewr_cases import old_deck,section,SEED,JOBS,TEXT,MORE,PRE,VIEW,Random
    names=["Qo"+t[2:]if t.startswith("Lo")else t for t in examples.fresh(i)]
    held=old_deck(i,True)
    ban={section(t)[0][k]for t,a,b in held for k in (a,b)}
    assert len(names)==len(set(names))==512 and not set(names)&ban
    rng=Random(SEED+99+i)
    for j in range(1024):
        a,b=rng.sample(names,2)
        kind=rng.choice(JOBS)[0]
        raw=rng.choice(TEXT).format(a=a,job=kind)
        part=rng.choice(MORE).format(b=b)
        body=(part,raw)if j%2 else (raw,part)
        shot=" ".join((rng.choice(PRE),*body)).strip()
        seen,_=section(shot)
        assert seen.count(a)==seen.count(b)==1 and len(shot)<=VIEW
        yield shot,seen.index(a),seen.index(b)


def lenses(i):
    rows=list(disjoint(i))
    assert len(rows)==len(set(z[0]for z in rows))==1024
    f=torch.from_numpy(np.stack([c.section(t)[1]for t,_,_ in rows]))
    y,z=torch.tensor([p[1:]for p in rows]).unbind(1)
    return (f,y,z),w.stamp(rows)


def build(h,i,phase):
    data.check(h)
    t0=monotonic()
    assert phase in ("fit","repeat")
    base=home(h,i)
    rows,meta=lesson(h,i)
    small,signature=lenses(i)
    fresh,test=openings(i,True)
    meta.update(practice=signature,fresh=test,epochs=EPOCHS,batch=BATCH,rate=RATE)
    proof=dict(spec=meta,arms={})
    for a in (*c.ARMS,"inspect"):
        data.free(h)
        m,score=train_one(i,a,small if a=="inspect"else rows)
        if a=="inspect":score.update(location=resolve(m,fresh))
        file=base/(a+".f32")
        if phase=="fit":fit.save(file,fit.native_bytes(m))
        assert w.digest(file)==score["after"]
        other=c.make(i,a)
        w.load_flat(file,other,other.count,score["after"])
        assert w.flat(m)==w.flat(other)
        proof["arms"][a]=score
        print("SOURCEVIEWR",phase,i,a,score["updates"],score["last"],round(monotonic()-t0,2),flush=True)
    if phase=="repeat":assert proof==w.read(base/"fit.json")["proof"]
    fit.write(base/(phase+".json"),dict(proof=proof,seconds=monotonic()-t0))
    print("Verified fit",i,phase,w.stamp(proof),flush=True)


if __name__=="__main__":build(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
