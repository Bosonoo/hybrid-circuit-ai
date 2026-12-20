"""Closed loop scores, state exchanges and selective disconnections on fixed cases."""
import argparse
from pathlib import Path
import sys
import time
import json
from hashlib import sha256
import io
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from district_world import Scene,DEVELOP,panel,proof
from district_cell import ARMS,build
from district_run import setup,settings,digest,store,directory,compare,signature,INPUTS


def resume_check(cam,v):
    # Serialise the live numerical state and actual simulated holder.
    # Two simulation instances share the fixed deck, with independent dynamics.
    saved=io.BytesIO()
    np.savez(saved,xy=cam.xy,v=v.numpy(),t=cam.t,down=cam.down,picked=cam.picked)
    r=Scene(cam.data)
    saved.seek(0)
    with np.load(saved,allow_pickle=False) as data:
        r.xy=data["xy"]
        r.t=int(data["t"].item())
        r.down=data["down"]
        r.picked=data["picked"]
        y=torch.from_numpy(data["v"])
    assert np.array_equal(r.frame(),cam.frame())
    return r,y


@torch.inference_mode()
def rollout(net,world,variant="standard"):
    # First replay the whole history, including every action, after serialising
    # the pre-question state. A swap moves only the neural voltage.
    cam=Scene(world)
    cut=variant if variant.startswith("off") or variant=="between" else ""
    w=net.matrix(cut)
    v=net.initial(cam.n)
    tape=sha256()
    pressure=[]
    errors=[]
    identity=[]
    edges=[]
    raw=[]
    memory=None
    replay=None
    while cam.t<cam.length:
        t=cam.t
        if t==cam.horizon:
            memory=sha256(v.numpy().tobytes()).hexdigest()
            if variant=="swap":
                v=v[torch.arange(cam.n)^1]
            elif variant=="clear":
                v=torch.zeros_like(v)
            if variant=="standard":
                replay=resume_check(cam,v)
        cycles=3 if variant=="extra" and t==cam.horizon else 1
        image=cam.frame()
        y,logits,v=net(image,v,w,cycles,cut)
        if replay is not None:
            other,state=replay
            p,z,state=net(other.frame(),state,w)
            assert torch.equal(p,y) and torch.equal(z,logits) and torch.equal(state,v)
            other.apply(p.numpy())
            replay=(other,state)
        action=y.numpy()
        assert np.isfinite(action).all()
        tape.update(action.tobytes())
        e,click=cam.apply(action)
        if replay is not None:
            assert np.array_equal(cam.xy,other.xy) and np.array_equal(cam.down,other.down)
            assert np.array_equal(cam.picked,other.picked)
        errors.append(e)
        edges.append(click)
        pressure.append(cam.down)
        identity.append(logits[:,3:].argmax(-1).numpy())
        raw.append(action)
    trace=dict(errors=np.stack(errors),edges=np.stack(edges),pressure=np.stack(pressure),
               answers=np.stack(identity),actions=np.stack(raw))
    return trace,dict(frames=cam.length,active=cam.horizon,tape=tape.hexdigest(),
        memory=memory or "",replay=int(replay is not None))


def grade(world,trace):
    n=len(world["start"])
    t=world["tracks"].shape[1]
    motor=trace["errors"][6:t]
    good=((motor<=4).sum(0)*10>=9*len(motor))
    early=trace["pressure"][:t].any(0)
    held=trace["pressure"][-1]
    all_edges=trace["edges"].sum(0)
    chase=good&~early
    if t!=len(trace["answers"]):
        first=trace["answers"][t]
        recall=first==world["answer"]
        after=trace["edges"][t:]
        contact=after.sum(0)>0
        proper=(after&(trace["errors"][t:]<=4.)).any(0)&(all_edges==1)&~held
        correct=chase&proper
        reason=np.select([early,~good,~contact,held,all_edges!=1,~proper],
                        [1,2,3,4,5,6],default=0)
    else:
        first=np.full(n,-1)
        recall=np.zeros(n,bool)
        proper=np.zeros(n,bool)
        correct=chase
        reason=np.select([early,~good],[1,2],default=0)
    assert np.all(correct==(reason==0))
    rows=[]
    for j in range(n):
        rows.append(dict(index=j,pair=j//2,edit=int(world["apply"][j]),focus=int(world["focus"][j]),
            early=int(early[j]),stuck=int(held[j]),moves=int(good[j]),chase=int(chase[j]),
            recall=int(recall[j]),choice=int(first[j]),hit=int(proper[j]),
            edges=int(all_edges[j]),complete=int(correct[j]),failure=int(reason[j]),
            mean=round(float(motor[:,j].mean()),6),peak=round(float(motor[:,j].max()),6)))
    return rows


def totals(rows):
    a=np.array([r["focus"] for r in rows]).astype(bool)
    stats=dict(n=len(rows),pairs=len(rows)//2)
    for name in ("moves","early","stuck","chase","recall","hit","complete"):
        raw=np.array([r[name] for r in rows],bool)
        pair=raw[::2]&raw[1::2]
        stats[name]=int(raw.sum())
        stats[name+"_both"]=int(pair.sum())
        if name in ("complete","recall"):
            stats[name+"_revised"]=int(pair[a[::2]].sum())
            stats[name+"_protected"]=int(pair[~a[::2]].sum())
    stats.update({"first"+str(k):sum(int(r["failure"]==k) for r in rows) for k in range(7)})
    return stats


def variants(arm,step,deck):
    yield "standard"
    if deck=="added" or step==1600:
        return
    if deck!="isolated":
        yield from ("swap","clear","extra")
    if arm!="gru":
        yield from ("off0","off1","off2","off3","between")


def measure(root,arm,seed,step):
    setup("cpu",seed)
    path=directory(root,arm,seed)
    cfg=json.loads((path/"settings.json").read_bytes())
    net=build(arm,seed)
    assert cfg==settings(arm,seed,net)
    item=torch.load(path/f"save{step:04d}.pt",map_location="cpu",weights_only=True)
    assert item["plan"]==signature(cfg) and item["step"]==step
    net.load_state_dict(item["model"])
    net.eval()
    weights=compare(net)
    assert weights==item["history"][-1]["weights"] and item["restart"]["exact"]
    for name in DEVELOP:
        world=panel(name)
        assert proof(world)==INPUTS[name]
        for variant in variants(arm,step,name):
            out=path/(f"{step}_{name}_{variant}.json")
            program=digest(Path(__file__))
            if out.exists():
                d=json.loads(out.read_bytes())
                assert d["program"]==program and d["weights"]==weights
                continue
            start=time.monotonic()
            trace,checks=rollout(net,world,variant)
            rows=grade(world,trace)
            counts=totals(rows)
            data=io.BytesIO()
            np.savez_compressed(data,**trace)
            payload=data.getvalue()
            proof_path=out.with_suffix(".npz")
            with proof_path.open("xb") as f:
                f.write(payload)
            store(out,dict(program=program,weights=weights,arm=arm,seed=seed,step=step,world=name,
                      plan=signature(cfg),exam=INPUTS[name],trace=sha256(payload).hexdigest(),
                      intervention=variant,checks=checks,scores=counts,seconds=time.monotonic()-start))
            if variant=="standard":
                print(arm,seed,step,name,*[counts[k] for k in ("chase","recall","hit","complete_both","early","stuck")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("step",type=int,choices=(1200,1600))
    x=p.parse_args()
    measure(x.root,x.arm,x.seed,x.step)
