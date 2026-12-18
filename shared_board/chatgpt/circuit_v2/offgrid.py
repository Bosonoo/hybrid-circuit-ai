"""Sampled simultaneous deadlines without synchronising clock and targets."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import beat_world as b
import checkpoint as ck
import chime as c
from fit_chime import banks
from trainer import now
from visit_full import fp,read


WORLD=21121963
N=128
CLOCKS=("10ms","20ms","25ms","7to33","10to50")
ORDERS=("ordinary","prelude","reversed")
VERSIONS=("original","boundary")


def timeline(j,clock):
    if clock.endswith("ms"):
        length=int(clock[:-2])
        return np.full(3600//length,length,dtype=np.int64)
    rng=np.random.default_rng(WORLD+10000*CLOCKS.index(clock)+j)
    centre,spread=(20,13) if clock=="7to33" else (30,20)
    p=rng.integers(-spread,spread+1,1800//centre)
    return centre+rng.permutation(np.r_[p,-p])


def deck(clock,order):
    assert clock in CLOCKS and order in ORDERS
    dt=np.stack([np.r_[20,timeline(i,clock)] for i in range(N)])
    ms=dt.cumsum(1)-20
    assert (ms[:,-1]==3600).all()
    starts=np.empty((N,2),dtype=np.int64)
    duration=np.empty_like(starts)
    flashes=np.zeros_like(dt)
    moves=np.zeros_like(dt)
    noise=np.empty_like(ms,dtype=np.float32)
    for j,t in enumerate(ms):
        r=np.random.default_rng(WORLD+j)
        for k in (0,1):
            while True:
                duration[j,k]=r.integers(215,1800)
                if duration[j,k]%5:
                    break
        lead=int(r.integers(145,356))
        lag=int(r.integers(75,436))
        a=int(np.searchsorted(t,lead if order=="prelude" else 0))
        second=int(np.searchsorted(t,t[a]+lag))
        starts[j]=[second,a] if order=="reversed" else [a,second]
        noise[j]=r.uniform(-.5,.5,3601)[t]
        event=0
        while True:
            event+=int(r.integers(66,241))
            if event>3600:
                break
            step=np.searchsorted(t,event)
            flashes[j,step]=int(r.random()<.5)
            moves[j,step]=r.choice((-1,0,1))
    assert len(set(map(tuple,duration)))==N
    return b.data(dt,starts,duration/200.,flashes,moves,noise)


def analyse(prediction,task):
    ms=task.ms
    out=prediction.detach().cpu().double().numpy()*np.asarray(b.SCALES)
    assert np.isfinite(out).all() and out.shape==tuple(task.y.shape)
    duration=np.rint(task.digits*200).astype(np.int64)
    assert np.allclose(duration,task.digits*200,rtol=0.,atol=1.e-10)
    starts=np.take_along_axis(ms,task.starts,1)
    due=starts+duration
    assert (due<ms[:,[-1]]).all()
    sign=(out[:,:,1:3]<=0.)&(ms[:,:,None]>=starts[:,None,:])
    index=sign.argmax(1)
    first=np.take_along_axis(ms,index,1)
    arrived=sign.any(1)
    offset=first-due
    nearest=np.abs(ms[:,:,None]-due[:,None,:]).min(1)
    err=np.abs(offset)
    order=(arrived.all(1)&(np.sign(first[:,1]-first[:,0])==np.sign(due[:,1]-due[:,0])))
    age=ms-starts[:,[0]]
    age_err=np.abs(out[:,:,0]*1000.-age)
    elapsed=age_err[age>=0]
    end=np.rint(out[:,-1,4:]).astype(np.int64)
    target=np.rint(task.y[:,-1,4:].numpy()*np.asarray(b.SCALES[4:])).astype(np.int64)
    rows=[]
    for j in range(len(ms)):
        rows.append(dict(i=j,duration=duration[j].tolist(),start=starts[j].tolist(),due=due[j].tolist(),
            first=[int(t) if found else None for t,found in zip(first[j],arrived[j],strict=True)],
            offset=[int(t) if found else None for t,found in zip(offset[j],arrived[j],strict=True)],
            nearest=nearest[j].tolist(),order=bool(order[j]),guess=end[j].tolist(),gold=target[j].tolist()))
    def total(a):
        return int(a.sum())
    within=(err<=20)&arrived
    closest=(err==nearest)&arrived
    distinct=due[:,0]!=due[:,1]
    n=len(ms)
    grades=dict(n=n,possible=total((nearest<=20).all(1)),possible_exact=total((nearest==0).all(1)),
         both=total(within.all(1)),exact=total(((err==0)&arrived).all(1)),
         closest=total(closest.all(1)),distinct=total(distinct),ordered=total(order&distinct),
         count=total(end[:,0]==target[:,0]),distance=total(end[:,1]==target[:,1]),
         elapsed_mae=float(elapsed.mean()),elapsed_n=len(elapsed))
    for k,letter in enumerate(("a","b")):
        ok=arrived[:,k]
        vals=offset[ok,k]
        grades.update({letter+"_within":total(within[:,k]),letter+"_closest":total(closest[:,k]),
                       letter+"_miss":total(~ok),letter+"_exact":total(vals==0),
                       letter+"_early":total(vals<0),letter+"_late":total(vals>0),
                       letter+"_signed_ms":int(vals.sum()),letter+"_abs_ms":int(abs(vals).sum())})
    grades["passed"]=bool(grades["both"]>=.8*n and min(grades["a_within"],grades["b_within"])>=.85*n
        and grades["ordered"]>=.95*grades["distinct"] and min(grades["count"],grades["distance"])>=.9*n)
    grades["strict"]=bool(grades["passed"] and grades["closest"]>=.8*n)
    return rows,grades


def load(suite,seed,version):
    branch="boundary" if version=="boundary" else ""
    name=f"v2chime{branch}{seed}"
    meta=json.loads((ck.private(name)/"chime.json").read_bytes())
    assert meta["seed"]==seed and meta["sha256"]==fp(meta["checkpoint"])
    assert bool(meta.get("boundary"))==bool(branch) and tuple(meta["arms"])==c.ARMS
    proof=json.loads((ck.private(f"v2chimeagain{branch}{seed}")/"replay.json").read_bytes())
    assert proof["parent"]==name and proof["seed"]==seed and proof["sha256"]==meta["sha256"]
    assert len(proof["replay"])==len(suite) and all(z["success"] for z in proof["replay"])
    snapshot=read(meta["checkpoint"],"cpu")["snapshot"]
    for arm,net in suite.items():
        net.load_state_dict(snapshot[arm]["model"],strict=True)
    return dict(parent=name,sha256=meta["sha256"])


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.perf_counter()
    folder=ck.private(a.name)
    suite,_=banks(a.seed)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=a.seed,world=WORLD,n=N,clocks=CLOCKS,orders=ORDERS,versions=VERSIONS,arms=c.ARMS,
              at=now(),device="cpu",usd=0.,os_input=False,steps=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source()))
    panels=[]
    refs={}
    kept={}
    for version in VERSIONS:
        refs[version]=load(suite,a.seed,version)
        for order in ORDERS:
            for clock in CLOCKS:
                task=deck(clock,order)
                digest=b.digest(task)
                trials=[]
                for arm,net in suite.items():
                    start=time.perf_counter()
                    out,last=net(task.x)
                    seconds=time.perf_counter()-start
                    rows,grades=analyse(out,task)
                    common=(clock,order,arm)
                    verify=out[:,:,[0,3,4,5]]
                    if version==VERSIONS[0]:
                        kept[common]=(digest,verify.clone(),last.clone())
                    else:
                        proof,previous,state=kept.pop(common)
                        assert digest==proof and torch.equal(previous,verify) and torch.equal(last,state)
                    trials.append(dict(arm=arm,rows=rows))
                    panels.append(dict(version=version,order=order,clock=clock,arm=arm,proof=digest,
                                       seconds=seconds,**grades))
                ck.record(folder/f"{version}_{order}_{clock}.json",dict(proof=digest,runs=trials))
            print(version,order,[r["both"] for r in panels if r["version"]==version and
                         r["order"]==order and r["arm"]=="charge"],flush=True)
    assert not kept
    ck.record(folder/"offgrid.json",dict(**meta,panels=panels,parents=refs,seconds=time.perf_counter()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
