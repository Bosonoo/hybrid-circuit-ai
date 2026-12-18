"""Diagnostic scale change on the incoming charge. No new parameters."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.nn import functional as F
import beat_world as b
import chime as c
import checkpoint as ck
import offgrid as o
from trainer import now


ORIGIN=21241107
ARMS=("charge","nominal","compensated","scaled")
INTERVENTIONS=("native","quarter","no_interval_current")
EXTRA=("10ms","20ms","10uneven","20uneven")


def stretch(name,order):
    period=int(name[:2])
    n=5000//period
    dts=np.full((o.N,n+1),period,dtype=np.int64)
    dts[:,0]=20
    if name.endswith("uneven"):
        span=3 if period==10 else 13
        for j in range(o.N):
            rng=np.random.default_rng(ORIGIN+period*200+j)
            d=rng.integers(-span,span+1,n//2)
            dts[j,1:]+=rng.permutation(np.r_[d,-d])
    ms=dts.cumsum(1)-20
    assert (ms[:,-1]==5000).all()
    dials=np.zeros((o.N,2),dtype=np.int64)
    starts=np.zeros_like(dials)
    lights=np.zeros_like(ms)
    steps=np.zeros_like(ms)
    noise=np.empty_like(ms,dtype=np.float32)
    for i,samples in enumerate(ms):
        g=np.random.default_rng(ORIGIN+i)
        dials[i]=g.integers(43,360,2)*5+g.integers(1,5,2)
        starts[i,int(order=="ordinary")]=np.searchsorted(samples,g.integers(75,436))
        noise[i]=g.uniform(-.5,.5,5001)[samples]
        event=0
        while True:
            event+=int(g.integers(66,241))
            if event>5000:
                break
            k=int(np.searchsorted(samples,event))
            lights[i,k]=int(g.random()<.5)
            steps[i,k]=g.choice((-1,0,1))
    assert len(set(map(tuple,dials)))==o.N
    return b.data(dts,starts,dials/200.,lights,steps,noise)


def examine(net,view,kind):
    assert net.arm in ARMS and kind in INTERVENTIONS
    delta=view[:,:,:1]+1.
    h=net.initial(view)
    current=view
    if kind=="no_interval_current":
        current=view.clone()
        current[:,:,0]=0.
    full=F.linear(current,net.projection).repeat(1,1,3)*c.CHARGE
    duration=torch.ones_like(delta) if net.arm=="nominal" else delta
    z=torch.exp(-.02*duration*net.rate)
    if net.arm in ("charge","nominal"):
        arrival=full
    else:
        amount=1.-torch.exp(-.02*net.rate) if net.arm=="compensated" else 1.-z
        arrival=amount*full.tanh()
    factor=4 if kind=="quarter" else 1
    result=[]
    for keep,impulse in zip(z.unbind(1),(arrival/factor).unbind(1),strict=True):
        h=(keep*h+impulse).clamp(-1.,1.)
        result.append(h)
    state=torch.stack(result,1)
    pred=F.linear(state.double(),net.readout[:-1].T*factor,net.readout[-1])
    return pred,state


def evaluate(net,task,kind,baseline):
    out,state=examine(net,task.x,kind)
    saturated=(state.abs()>=1.)
    limit=saturated.any(2).numpy()
    effective=limit.any(1)
    first=np.where(effective,task.ms[np.arange(o.N),limit.argmax(1)],-1)
    if kind=="native":
        y,h=net(task.x)
        assert torch.equal(y,out) and torch.equal(h,state[:,-1])
    if kind=="quarter":
        same=~torch.from_numpy(baseline[1])
        assert torch.equal(baseline[0][same],out[same])
    details,marks=o.analyse(out,task)
    heights=state.abs().amax((0,1))
    info=dict(cases=int(effective.sum()),crossings=int(saturated.sum()),sites=int((heights>=1.).sum()),
             peak=float(heights.max()),earliest=int(first[effective].min()) if effective.any() else None)
    # Bitsets allow independent check of overlap between saturation and outcomes.
    tape=[dict(first=int(t),within=all(e is not None and abs(e)<=20 for e in row["offset"]),
              count=row["guess"][0]==row["gold"][0],distance=row["guess"][1]==row["gold"][1],
              offset=row["offset"],prediction=row["guess"],target=row["gold"])
            for t,row in zip(first,details,strict=True)]
    return (out,effective),dict(**marks,**info),tape


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite,_=o.banks(a.seed)
    ref=o.load(suite,a.seed,"boundary")
    prior=json.loads((ck.private(a.reference)/"offgrid.json").read_bytes())
    assert prior["parents"]["boundary"]==ref and prior["seed"]==a.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(at=now(),seed=a.seed,reference=a.reference,sha256=ref["sha256"],origin=ORIGIN,n=o.N,
           controls=ARMS,changes=INTERVENTIONS,extra=EXTRA,device="cpu",updates=0,usd=0.,os_input=False)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source()))
    panels=[]
    for track in ("offgrid","long"):
        clocks=o.CLOCKS if track=="offgrid" else EXTRA
        orders=o.ORDERS if track=="offgrid" else ("ordinary","reversed")
        for order in orders:
            for clock in clocks:
                task=o.deck(clock,order) if track=="offgrid" else stretch(clock,order)
                proof=b.digest(task)
                tape=[]
                for arm in ARMS:
                    baseline=None
                    for kind in INTERVENTIONS:
                        cache,grades,items=evaluate(suite[arm],task,kind,baseline)
                        if kind=="native":
                            baseline=cache
                            if track=="offgrid":
                                reference=[p for p in prior["panels"] if p["arm"]==arm and p["order"]==order
                                     and p["clock"]==clock and p["version"]=="boundary"]
                                assert len(reference)==1 and reference[0]["proof"]==proof
                                assert all(val==reference[0][k] for k,val in grades.items() if k in reference[0])
                        tape.append(dict(arm=arm,intervention=kind,items=items))
                        panels.append(dict(track=track,order=order,clock=clock,proof=proof,
                                           arm=arm,intervention=kind,**grades))
                ck.record(folder/f"{track}_{order}_{clock}.json",dict(proof=proof,runs=tape))
            print(track,order,round(time.perf_counter()-start,2),flush=True)
    assert len(panels)==23*4*3
    ck.record(folder/"headroom.json",dict(**meta,panels=panels,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
