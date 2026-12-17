"""R3STILL. Y8 closed-loop exam. No teacher or hidden labels for the eye."""
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import CODE,TAGS,ARMS,OUT,checksum,fingerprint
from still_fit import trained,store
from still_world import ve,Night,Faint,render

B,T=200,1500
SEED=7
TESTS=[(arm,k) for arm in ARMS for k in ("grey","night")]+[
        (a,k) for k in ("shutter","faint") for a in ("blink","both")]


def worlds(seed,theme,n):
    factory={"night":Night,"faint":Faint}.get(theme,ve.World)
    group=[factory(np.random.default_rng([seed,99,b]),"PF") for b in range(n)]
    if theme=="shutter":
        for world in group:
            if world.target is None:
                world._new_target()
    return group


def fresh(t,w,cold):
    return dict(start=t,hit=None,cold=cold,origin=w.pos.copy().tolist(),
                distance=0.,stop=[],first_crop=None,accepted=None)


def promote(row,delta,tick):
    row["distance"]+=float(np.linalg.norm(delta))


def inspect(rows,tick,frame,where,accepted,aim,available):
    for i,entry in enumerate(rows):
        if entry is None:
            continue
        elapsed=tick-entry["start"]
        if available and entry["first_crop"] is None:
            edge=frame[i].target
            for centre,size in zip(where[i],(24,16,8,8,8),strict=True):
                top=centre-size//2
                if np.all(edge>=top) and np.all(edge+4<=top+size):
                    entry["first_crop"]=elapsed
                    break
        if entry["accepted"] is None and accepted[i] and np.linalg.norm(frame[i].centre()-aim[i])<=1.:
            entry["accepted"]=elapsed

@torch.inference_mode()
def movie(model,arm,theme,n=B,horizon=T,seed=SEED):
    # Adapted from vision_eye.run_bench. Reuse World and World.step.
    # Each arm runs its own closed loop. Different arrival times can
    # change exposure to later events. Count each denominator afresh.
    screen=worlds(seed,theme,n)
    st=model.initial(n)
    history=[]
    current=[None if w.target is None else fresh(0,w,True) for w in screen]
    quiet=[]
    idle=[[0,0] if w.target is None else None for w in screen]
    digest=fingerprint(render(screen))
    delays=[]
    commands=0
    spurious=0
    for j in range(horizon):
        frame,hand=render(screen)
        available=theme!="shutter" or j>=8
        begin=time.perf_counter_ns()
        st,move,velocity,seen,centres=model(frame,hand,st,arm,available)
        delays.append(time.perf_counter_ns()-begin)
        if j==30:
            # Record an exact restart check, including the reference.
            checkpoint=fingerprint(st)
            copy=type(st)(*(u.clone() for u in st))
        if j==31:
            retry=model(frame,hand,copy,arm,available)
            assert fingerprint(copy)==checkpoint and fingerprint(st)==fingerprint(retry[0])
            assert all(torch.equal(a,b) for a,b in zip((move,velocity,seen,centres),retry[1:],strict=True))
        inspect(current,j,screen,centres.numpy(),seen.tolist(),st.aim.numpy(),available)
        mv=move.tolist()
        velocity=velocity.numpy().astype(np.float64)
        hits=seen.tolist()
        commands+=sum(mv)
        for b,w in enumerate(screen):
            rest=idle[b]
            if rest is not None:
                rest[1]+=int(mv[b])
                spurious+=int(hits[b])
            old=w.pos.copy()
            w.step(bool(mv[b]),velocity[b],None,practice=False)
            row=current[b]
            if row is not None:
                promote(row,w.pos-old,j)
                if w.event=="hit":
                    row["hit"]=j+1-row["start"]
                    row["direct"]=float(np.linalg.norm(w.pos-row["origin"]))/max(row["distance"],1.e-6)
                if w.phase=="hold" and w.target is not None:
                    row["stop"].append(float(np.linalg.norm(w.centre()-w.pos)))
            if w.event=="target":
                if rest is not None:
                    quiet.append([j+1-rest[0],rest[1]])
                    idle[b]=None
                current[b]=fresh(j+1,w,False)
            elif w.event in ("target_gone","target_missed"):
                history.append(current[b])
                current[b]=None
                idle[b]=[j+1,0]
    for row,rest in zip(current,idle,strict=True):
        if rest is not None and horizon-rest[0]>=50:
            quiet.append([horizon-rest[0],rest[1]])
        if row is not None and (row["hit"] is not None or horizon-row["start"]>=100):
            history.append(row)
    return dict(style=theme,arm=arm,seed=seed,n=n,ticks=horizon,begin=digest,events=history,
                rests=quiet,move=commands,accepted_idle=spurious,ns=delays,recovered=checkpoint,
                state=sum(z[0].numel()*z.element_size() for z in st))


@torch.inference_mode()
def latency(model,seed,count=384):
    # One independent live 20 ms tick. A changing simulator, never an
    # operating system capture. Warmup excluded. This includes rendering,
    # conversion, selection and committing the simulated movement.
    w=worlds(seed,"grey",1)[0]
    st=model.initial(1)
    times=[]
    for i in range(count+32):
        t=time.perf_counter_ns()
        frame,hand=render([w])
        mid=time.perf_counter_ns()
        st,m,v,_,_=model(frame,hand,st)
        end=time.perf_counter_ns()
        w.step(bool(m[0]),v[0].numpy().astype(np.float64),None,practice=False)
        done=time.perf_counter_ns()
        if i>=32:
            times.append([end-mid,done-t])
    return times


def examine(tag):
    model=trained(tag)
    start=int(time.time())
    before=checksum(model)
    root=OUT/CODE
    panels=[]
    for mode,theme in TESTS:
        short=theme in ("shutter","faint")
        t0=int(time.time())
        view=movie(model,mode,theme,horizon=110 if short else T,seed=19673 if short else SEED)
        name=tag+"_"+theme+"_"+mode+".json"
        store(root/name,dict(tag=tag,model=before,started=t0,ended=int(time.time()),**view))
        panels.append(name)
        print(tag,mode,theme,int(time.time())-t0,flush=True)
    sample=latency(model,57481)
    assert checksum(model)==before
    store(root/(tag+"_test.json"),dict(tag=tag,model=before,started=start,ended=int(time.time()),
            panels=panels,single_ns=sample))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        examine(t)
