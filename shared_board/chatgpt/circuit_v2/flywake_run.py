"""FLYWAKE. Fixed post-stop state and input interventions on FLYLOOP."""
from pathlib import Path
import hashlib,json,time,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyloop_run as f
from flyloop_exam import angles,pattern,seal


PANELS=("long","new","dense")
ARMS=("normal","copy","rotate","donor","uniform","zero","empty")


def score(out,base,x,m):
    # Score only cancellations, on physical time from first stop cue.
    _,b,e,_,n=m["bounds"]
    z=out[b:,-128:].double().numpy()
    w=base[b:,-128:].double().numpy()
    target=x[0,-128:,:2].double().numpy()
    t=x[b:,-128:,6].double().numpy().cumsum(0)*20
    mag=np.linalg.norm(z,axis=-1)
    assert np.isfinite(z).all()
    active=mag[-1]>=.5
    possible=active&(np.linalg.norm(w[-1],axis=-1)>=.5)
    distance=angles(z[-1],w[-1])
    raw=mag<=.15
    quiet=raw[:-2]&raw[1:-1]&raw[2:]
    after=np.zeros_like(raw)
    after[3:]=np.maximum.accumulate(quiet[:-1],0)
    lost=after&(~raw)
    fast=after&(mag>=.5)
    late=lost.any(0)
    at=lost.argmax(0)
    times=t[at[late],np.where(late)[0]]
    marks=dict(hushed=quiet.any(0),still=quiet[-1],active=active,
        relevant=possible,retain=possible&(distance<=15.),flip=possible&(distance>=165.),
        old=active&(angles(target,z[-1])<=15.),recur=late,strong=fast.any(0),
        during=quiet[:e-b-2].any(0),apart=(np.max(np.abs(z-w),axis=(0,2))>1e-4))
    return dict(ms=int(times.sum()),millivolts=int(round(mag[-1].sum()*1000)),
        output=seal(out),**{k:pattern(v) for k,v in marks.items()})


@torch.no_grad()
def examine(root,i,a,reverse):
    p=f.site(root,i,a)
    proof=json.loads((p/"replay.json").read_bytes())["proof"]
    assert proof==json.loads((p/"fit.json").read_bytes())["proof"] and proof["scripts"]==f.scripts()
    assert proof["final"]==seal((p/"final.pt").read_bytes())
    obj=torch.load(p/"final.pt",map_location="cpu",weights_only=True)
    model=f.models.create(a,i)
    model.load_state_dict(obj["net"])
    model.eval()
    assert proof["last"]==f.digest(model)
    results={}
    for panel in (reversed(PANELS) if reverse else PANELS):
        x,y,m=f.c.decks(1,schedule=panel)
        ref=proof["stats"][panel]
        base,s=model.flow(x)
        assert ref["deck"]==seal(x,y) and ref["standard"]==seal(base,s)
        assert ref["arms"]["normal"]["hash"]==seal(base)
        b=m["bounds"][2]
        assert torch.equal(x[b:,-128::2],x[b:,-127::2])
        old=s[b-1].clone()
        idx=torch.arange(x.shape[1])^1
        rows={}
        for k in (reversed(ARMS) if reverse else ARMS):
            if k=="normal": out=base
            else:
                u=x[b:].clone()
                state=old.clone()
                if k=="rotate": u[...,:2].neg_()
                if k=="donor": state=old[idx]
                if k in ("uniform","empty"): u[...,:2].zero_()
                if k in ("zero","empty"): state.zero_()
                z,_=model.flow(u,state)
                out=torch.cat([base[:b],z])
            rows[k]=score(out,base,x,m)
        results[panel]=dict(start=seal(old),deck=ref["deck"],rows=rows)
    return dict(parent=seal((p/"replay.json").read_bytes()),last=proof["last"],panels=results)


def run(root,i,phase):
    assert phase in ("exam","replay") and not sys.flags.optimize
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t=time.monotonic()
    p=root/("v2flywake"+str(i))
    p.mkdir(exist_ok=True)
    reverse=phase=="replay"
    trials={}
    for a in (reversed(f.models.ARMS) if reverse else f.models.ARMS):
        trials[a]=examine(root,i,a,reverse)
    proof=dict(seed=i,source=seal(Path(__file__).read_bytes()),trials=trials)
    if reverse: assert proof==json.loads((p/"exam.json").read_bytes())["proof"]
    dest=p/(phase+".json")
    if dest.exists():
        assert json.loads(dest.read_bytes())["proof"]==proof
    else:
        f.save(dest,dict(proof=proof,seconds=time.monotonic()-t))
    print("FLYWAKE",phase,i,round(time.monotonic()-t,3),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
