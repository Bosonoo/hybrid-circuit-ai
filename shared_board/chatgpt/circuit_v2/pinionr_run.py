"""PINIONR. Repeat original matched exam and fresh layouts, in both orders."""
from pathlib import Path
import os
import sys
import json
from time import monotonic
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pinion_run import (origin as parent_code,atlas,sha,digest,Screen,locate,lattice,N,SALT,
                        BLOCK,LIMIT,KINDS,CONDITIONS,apply,which,check,load)
import pinionr_cell as motor
import pinionr_train as fit

PANELS={"earlier":SALT,"fresh":9347281}


def origin():
    here=Path(__file__).resolve().parent
    return parent_code()|{k:sha(here/(k+".py"))for k in ("pinionr_cell","pinionr_train","pinionr_run")}


def frames(h,s,num,deck_seed):
    images,source=atlas(h)
    rng=np.random.default_rng(deck_seed+s)
    targets=rng.integers(0,48,num)
    scenes=rng.choice(40000000,num,replace=False)+70000000
    shocks=rng.uniform(-1,1,(num,2))
    positions=[]
    centres=[]
    for i,j in enumerate(scenes.tolist()):
        case=dict(scene=j,face=i%6,delay=0,scatter=True,drop=False,cancel=False,phrase="")
        p=Screen(images,case)
        p.focus=True
        x=p.frame()
        z=lattice(x)
        observed,button=locate(x)
        assert not button and np.array_equal(observed,np.rint([p.x,p.y]))
        assert np.array_equal(z,p.spots)
        # The device is tested with the correct *selected key* here.
        # Its position is measured from pixels. Intent is tested elsewhere.
        centres.append(z)
        positions.append((p.x,p.y))
        if i%16==0:
            p.x,p.y=z[targets[i]]+[.409,-.498]
            p.down=True
            obs,pressed=locate(p.frame())
            assert pressed and np.array_equal(obs,np.rint([p.x,p.y]))
    centres=np.stack(centres)
    return dict(centres=centres,initial=np.asarray(positions),pick=targets,shock=shocks,
                target=centres[np.arange(num),targets],proof=[source,digest(scenes.tolist()),
                digest(targets.tolist()),digest(shocks.tolist()),digest(centres.tolist()),digest(positions)])



def track(params,kind,deck,pair,gain,weights,arm):
    pos=deck["initial"].copy()
    num=len(pos)
    old=np.zeros((num,params["out.weight"].shape[1]),np.float32)
    active=np.ones(num,bool)
    opening=np.zeros(num,int)
    peak=0.
    zero=np.zeros(num,np.float32)
    trace=sha256()
    for tick in range(1,LIMIT+1):
        a,v=motor.steer(params,kind,old,deck["target"],np.rint(pos).astype(np.float32),zero,pair,weights,arm)
        peak=max(peak,check(a))
        trace.update(a[active].tobytes())
        pos[active]=apply(pos,a,gain)[active]
        old[active]=v[active]
        press=active&(a[:,2]>=.65)
        opening[press]=tick
        active[press]=False
        if not active.any():break
    return pos,old,opening,peak,trace.hexdigest()


def branch(kind,params,deck,arm,condition,pair,cache,weights):
    gain={"slower":.98,"faster":1.02}.get(condition,1.)
    radius={"tight":10,"loose":14}.get(condition,12)
    error=deck["shock"]if condition=="noise"else None
    k=(arm,gain)
    if k not in cache:cache[k]=track(params,kind,deck,pair,gain,weights,arm)
    pos,state,opening,peak,trace=cache[k]
    hit=which(deck,pos,radius)
    ready=opening>0
    landed=ready&(hit==deck["pick"])
    n=len(pos)
    pressed=np.ones(n,np.float32)
    normal,_=motor.steer(params,kind,state,deck["target"],np.rint(pos).astype(np.float32),pressed,pair,weights,arm)
    # This is a supplied switch to isolate release feasibility. Both branches
    # start with exactly the same body, vision, hidden voltages and pending key.
    release=motor.withdraw(pair,pressed,pressed)
    peak=max(peak,check(normal),check(release))
    accepts=apply(pos,normal,gain,error)
    refuses=apply(pos,release,gain,error)
    ndown=ready&(normal[:,2]>.35)
    cdown=ready&(release[:,2]>.35)
    submitted=(hit>=0)&ready&~ndown&(which(deck,accepts,radius)==hit)
    correct=submitted&landed
    wrong=submitted&~landed
    unwanted=(hit>=0)&ready&~cdown&(which(deck,refuses,radius)==hit)
    travel=np.linalg.norm(refuses-pos,axis=1)*ready
    completed=correct&~unwanted&~cdown
    flags=dict(reached=landed,late=~ready,normal=correct,wrong=wrong,unwanted=unwanted,
               held=ndown,caught=cdown,moved=travel>0,pairs=completed)
    records=[]
    for start in range(0,n,BLOCK):
        a=slice(start,start+BLOCK)
        raw={k:np.packbits(v[a],bitorder="little").tobytes().hex() for k,v in flags.items()}
        records.append(dict(arm=arm,condition=condition,start=start,n=len(opening[a]),ticks=int(opening[a].sum()),
                           travel=float(travel[a].sum()),peak=peak,trace=trace,**raw))
    return records



def weights_hash(arrays):
    return digest({k:[a.shape,a.dtype.str,sha256(a.tobytes()).hexdigest()]for k,a in arrays.items()})


def run(h,seed,stage):
    assert stage in ("sample","train","replay")and seed in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=monotonic()
    base=h/("v2pinion"+str(seed))
    f=base/"replay.json"
    older=json.loads(f.read_bytes())["proof"]
    assert older["files"]==parent_code()and older==json.loads((base/"train.json").read_bytes())["proof"]
    pair=np.array(older["pair"],np.float32)
    directory=h/("v2pinionr"+str(seed))
    rev=stage=="replay"
    sample=stage=="sample"
    if not sample:directory.mkdir(exist_ok=True)
    order=lambda seq:reversed(seq)if rev else seq
    num=64 if sample else N
    info=dict(files=origin(),seed=seed,parent=sha(f),n=num,arms={},fixture={},fits={},
              recipe=[fit.STEPS,fit.RATE,fit.SALT,fit.BATCH,PANELS,LIMIT,BLOCK])
    coefficients={}
    for arm in order(("aligned","sham")):
        a,history=fit.train(seed,arm=="sham")
        info["arms"][arm]=dict(weights=weights_hash(a),steps=history,count=sum(v.size for v in a.values()))
        coefficients[arm]=a
        dest=directory/(arm+".npz")
        if not sample:
            if not rev and not dest.exists():
                with dest.open("xb")as stream:np.savez(stream,**a)
            with np.load(dest,allow_pickle=False)as z:
                assert weights_hash(dict(z))==weights_hash(a)
    for panel in order(tuple(PANELS)):
        d=frames(h,seed,num,PANELS[panel])
        info["fixture"][panel]=d["proof"]
        if not sample and panel=="earlier":assert d["proof"]==older["fixture"]
        for kind in order(KINDS):
            p=h/("v2porthole"+kind+str(seed))
            params,receipt=load(p,"go")
            assert receipt["weights"]==older["fits"][kind]["weights"]
            table=[]
            cache={}
            for arm in order(motor.ARMS):
                weights=coefficients["sham"if arm=="sham"else"aligned"]
                for condition in order(CONDITIONS):
                    table+=branch(kind,params,d,arm,condition,pair,cache,weights)
            table.sort(key=lambda z:(z["arm"],z["condition"],z["start"]))
            if panel=="earlier"and not sample:
                ref=[dict(z,arm="prior")for z in older["fits"][kind]["rows"]if z["arm"]=="joint"]
                assert ref==[z for z in table if z["arm"]=="prior"]
            info["fits"][panel+"_"+kind]=dict(parent=sha(p/"fit.json"),weights=receipt["weights"],rows=table)
        print(stage,seed,panel,round(monotonic()-begin,2),flush=True)
    if sample:return
    if rev:assert json.loads((directory/"train.json").read_bytes())["proof"]==info
    p=directory/(stage+".json")
    if p.exists():assert json.loads(p.read_bytes())["proof"]==info
    else:
        with p.open("x",encoding="ascii")as f:
            json.dump(dict(proof=info,seconds=monotonic()-begin),f,sort_keys=True,allow_nan=False)
    print(seed,stage,digest(info),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
