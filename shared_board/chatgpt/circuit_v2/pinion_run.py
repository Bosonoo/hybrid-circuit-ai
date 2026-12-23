"""PINION, an offline motor isolation test. All schedules and true bounds are examiner only."""
from pathlib import Path
import json
import sys
import os
from hashlib import sha256
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinion_cell as motor
import pinion_train as fit
from keyway_world import Screen,atlas
from keyway_cell import locate,lattice
from postmark_mount import load

N=1024
BLOCK=64
SALT=3275727
LIMIT=180
KINDS=("rc","gru")
CONDITIONS=("ordinary","slower","faster","noise","tight","loose")


def sha(p):return sha256(p.read_bytes()).hexdigest()


def digest(a):
    return sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest()


def origin():
    here=Path(__file__).resolve().parent
    return {k:sha(here/(k+".py"))for k in
            ("pinion_run","pinion_cell","pinion_train","keyway_world","keyway_cell","porthole_cell","porthole_light")}


def frames(h,s,num):
    images,source=atlas(h)
    rng=np.random.default_rng(SALT+s)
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


def apply(x,v,gain=1.,error=None):
    motion=v[:,:2].astype(np.float64)*gain
    if error is not None:motion+=error*np.any(motion!=0,1,keepdims=True)
    motion/=np.maximum(1.,np.linalg.norm(motion,axis=1,keepdims=True)/6.)
    return np.clip(x+motion,[6.,6.],[793.,443.])


def check(a):
    peak=float(np.linalg.norm(a[:,:2],axis=1).max())
    assert np.isfinite(a).all()and np.all((a[:,2]>=0)&(a[:,2]<=1))and peak<=6.0001
    return peak


def which(deck,x,radius):
    hit=np.all(np.abs(deck["centres"]-x[:,None,:])<=radius,axis=2)
    k=hit.argmax(1)
    return np.where(hit.any(1),k,-1)


def track(params,kind,deck,pair,gain):
    pos=deck["initial"].copy()
    num=len(pos)
    old=np.zeros((num,params["out.weight"].shape[1]),np.float32)
    active=np.ones(num,bool)
    opening=np.zeros(num,int)
    peak=0.
    zero=np.zeros(num,np.float32)
    trace=sha256()
    for tick in range(1,LIMIT+1):
        a,v=motor.motion(params,kind,old,deck["target"],np.rint(pos).astype(np.float32),zero,pair)
        peak=max(peak,check(a))
        trace.update(a[active].tobytes())
        pos[active]=apply(pos,a,gain)[active]
        old[active]=v[active]
        press=active&(a[:,2]>=.65)
        opening[press]=tick
        active[press]=False
        if not active.any():break
    return pos,old,opening,peak,trace.hexdigest()


def branch(kind,params,deck,arm,condition,pair,cache):
    gain={"slower":.98,"faster":1.02}.get(condition,1.)
    radius={"tight":10,"loose":14}.get(condition,12)
    error=deck["shock"]if condition=="noise"else None
    k=(tuple(pair[0].tolist()),gain)
    if k not in cache:cache[k]=track(params,kind,deck,pair,gain)
    pos,state,opening,peak,trace=cache[k]
    hit=which(deck,pos,radius)
    ready=opening>0
    landed=ready&(hit==deck["pick"])
    n=len(pos)
    pressed=np.ones(n,np.float32)
    normal,_=motor.motion(params,kind,state,deck["target"],np.rint(pos).astype(np.float32),pressed,pair)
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


def run(h,seed,stage):
    assert stage in ("sample","train","replay")and seed in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=monotonic()
    pair,history=fit.train(seed)
    sample=stage=="sample"
    num=64 if sample else N
    d=frames(h,seed,num)
    directory=h/("v2pinion"+str(seed))
    rev=stage=="replay"
    order=lambda seq:reversed(seq)if rev else seq
    info=dict(files=origin(),seed=seed,fixture=d["proof"],n=num,history=history,pair=pair.tolist(),
              recipe=[fit.UPDATES,fit.RATE,fit.SALT,fit.BATCH,fit.SIGMA,SALT,LIMIT,BLOCK],fits={})
    for kind in order(KINDS):
        p=h/("v2porthole"+kind+str(seed))
        params,receipt=load(p,"go")
        assert receipt["kind"]==kind and receipt["seed"]==seed
        table=[]
        cache={}
        for arm in order(motor.ARMS):
            for condition in order(CONDITIONS):
                table+=branch(kind,params,d,arm,condition,motor.mix(pair,arm),cache)
        table.sort(key=lambda z:(z["arm"],z["condition"],z["start"]))
        info["fits"][kind]=dict(parent=sha(p/"fit.json"),weights=receipt["weights"],rows=table)
    print(seed,stage,num,pair.tolist(),digest(info),round(monotonic()-begin,3),flush=True)
    if sample:return
    directory.mkdir(exist_ok=True)
    if rev:assert json.loads((directory/"train.json").read_bytes())["proof"]==info
    p=directory/(stage+".json")
    if p.exists():assert json.loads(p.read_bytes())["proof"]==info
    else:
        with p.open("x",encoding="ascii")as f:
            json.dump(dict(proof=info,seconds=monotonic()-begin),f,sort_keys=True,allow_nan=False)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
