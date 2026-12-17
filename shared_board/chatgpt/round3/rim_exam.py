"""R3STILLR. Y8 examiner with a fresh deck, held shades and replay."""
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rim_cell import CODE,TAGS,OUT,ARMS,checksum,fingerprint
from rim_world import worlds,render
from rim_fit import trained,store
from still_exam import B,T,fresh,promote,inspect

SEED=251261
STRESS=278761
TESTS=[(arm,k) for arm in ARMS for k in ("faint","light","trace","shutter")]+[
       ("retry",k) for k in ("grey","night","stream")]


@torch.inference_mode()
def movie(model,arm,theme,n=B,horizon=T,seed=SEED):
    # Adapted from vision_eye.run_bench. Reuse World and World.step.
    # Each arm runs its own closed loop. Different arrival times can
    # change exposure to later events. Count each denominator afresh.
    screen=worlds(seed,"faint" if theme=="stream" else theme,n)
    effective=arm if arm in ("edges","retry") else "both"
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
        st,move,velocity,seen,centres=model(frame,hand,st,effective,available)
        delays.append(time.perf_counter_ns()-begin)
        if j==30:
            # Record an exact restart check, including the reference.
            checkpoint=fingerprint(st)
            copy=type(st)(*(u.clone() for u in st))
        if j==31:
            retry=model(frame,hand,copy,effective,available)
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
    t=int(time.time())
    archives=[]
    for arm,k in TESTS:
        base=trained(tag,arm)
        start=int(time.time())
        before=checksum(base)
        short=k in ("faint","light","trace","shutter")
        doc=movie(base,arm,k,horizon=110 if short else T,seed=STRESS if short else SEED)
        assert before==checksum(base)
        name=tag+"_"+k+"_"+arm+".json"
        store(OUT/CODE/name,dict(tag=tag,model=before,started=start,ended=int(time.time()),**doc))
        archives.append(name)
        print(tag,k,arm,int(time.time())-start,flush=True)
    sample=latency(trained(tag,"retry"),458851)
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=t,ended=int(time.time()),
                                        panels=archives,single_ns=sample))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
