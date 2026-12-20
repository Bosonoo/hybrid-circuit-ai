"""COMPASS. Own trajectories, opposite laws and state-only interventions."""
from pathlib import Path
import argparse
import copy
import time
from hashlib import sha256
import io
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compass_train as school
from compass_world import make,Display,PANELS,d
from compass_cell import tick,MODES,PARENTS

PROBES=("regular","swapped","moved","obscured")
MAIN=("base",*MODES)


def tests():
    for name in PANELS:
        for m in MAIN:
            yield name,m,"normal"
            if name in PROBES and m!="base":
                for k in ("clear","swap","sham"):
                    yield name,m,k
                if m=="held" and name in ("swapped","moved"):
                    yield name,m,"crosslayout"


def setup(cfg,nets):
    return dict(settings=school.signature(cfg),models={m:school.raw_weights(n) for m,n in nets.items()},
        program=school.receipt("compass_run"),trials=[list(q) for q in tests()])


def pack(q):
    return sha256(q.tobytes()).hexdigest()


def trace_key(data):
    return school.signature({k:pack(v) for k,v in data.items()})


def choose(values):
    left,right=values.unbind(1)
    return torch.where(right==left,-1,(right>left).long())


def repeated(rgb,state,core,net,mode,matrix,first):
    store=io.BytesIO()
    torch.save(state,store)
    store.seek(0)
    alt=torch.load(store,weights_only=True,map_location="cpu")
    other=tick(core,net,mode,alt,rgb.copy(),matrix)
    def exact(a,b):
        if a is None:
            return b is None
        if torch.is_tensor(a):
            return torch.equal(a,b)
        return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    assert exact(first,other)


@torch.inference_mode()
def trial(core,net,world,mode,probe,donor=None):
    cam=Display(world)
    state=core.initial(cam.n),torch.zeros(cam.n,6)
    matrix=core.matrix()
    presses=[]
    labels=[]
    places=[]
    signals=[]
    gates=[]
    check=0
    while cam.t<cam.length:
        rgb=cam.frame()
        # The evaluator may intervene on the first response exposure.
        # There is no intervention in any policy score.
        flip=probe if probe!="normal" and (probe=="clear" or cam.t==cam.horizon) else ""
        if probe=="crosslayout" and cam.t==cam.horizon:
            assert mode=="held" and donor.shape==state[1].shape
            state=state[0],donor[torch.arange(cam.n)^1]
            flip=""
        result=tick(core,net,mode,state,rgb,matrix,flip)
        if probe=="normal" and cam.t in (0,cam.horizon,cam.horizon+6):
            other=copy.deepcopy(cam)
            other.data["answer"]=5-other.data["answer"]
            other.data["side"]=1-other.data["side"]
            other.data["legend"]=5-other.data["legend"]
            other.data["permit"]=~other.data["permit"]
            assert np.array_equal(rgb,other.frame())
            repeated(other.frame(),state,core,net,mode,matrix,result)
            check+=1
        y,state,aux,answers=result
        labels.append(answers.argmax(1).numpy().astype(np.int8))
        if aux is not None:
            signals.append(state[1].numpy())
            places.append(choose(aux[3]).numpy().astype(np.int8) if mode!="base" else np.full(cam.n,-1,np.int8))
            gates.append(aux[4].numpy() if mode!="base" else np.zeros(cam.n,np.float32))
        presses.append(y.numpy())
        cam.apply(presses[-1])
    assert probe!="normal" or check==(1 if not signals else 3)
    trace=dict(commands=np.stack(presses),answer=np.stack(labels),place=np.asarray(places,dtype=np.int8),
               current=np.asarray(signals,dtype=np.float32),authority=np.asarray(gates,dtype=np.float32))
    return trace,check


def save(file,trace):
    if file.exists():
        with np.load(file,allow_pickle=False) as q:
            assert set(q.files)==set(trace) and all(np.array_equal(q[k],v) for k,v in trace.items())
        return
    f=io.BytesIO()
    np.savez_compressed(f,**trace)
    with file.open("xb") as out:
        out.write(f.getvalue())


def run(root,arm,seed):
    core,nets,cfg=school.restore(root,arm,seed)
    path=root/("v2compass"+arm+str(seed))
    path.mkdir(exist_ok=True)
    stamp=setup(cfg,nets)
    if not (path/"settings.json").exists():
        school.store(path/"settings.json",stamp)
    assert school.load(path/"settings.json")==stamp
    now=time.monotonic()
    complete={}
    for deck,mode,probe in tests():
        name="_".join((deck,mode,probe))
        out=path/(name+".json")
        tape=out.with_suffix(".npz")
        if not out.exists():
            t=time.monotonic()
            scene=make(deck)
            assert d.proof(scene)==cfg["panels"][deck]
            donor=None
            if probe=="crosslayout":
                with np.load(path/"regular_held_normal.npz",allow_pickle=False) as old:
                    donor=torch.from_numpy(old["current"][0])
            trace,check=trial(core,nets.get(mode,nets["direct"]),scene,mode,probe,donor)
            if probe=="sham":
                assert trace_key(trace)==school.load(path/("_".join((deck,mode,"normal"))+".json"))["key"]
            save(tape,trace)
            school.store(out,dict(deck=deck,mode=mode,probe=probe,key=trace_key(trace),
                     scenes=d.proof(scene),code=school.signature(stamp),trace=school.digest(tape),
                     replay=check,seconds=time.monotonic()-t))
        doc=school.load(out)
        assert doc["code"]==school.signature(stamp) and doc["trace"]==school.digest(tape)
        complete[name]=school.digest(out)
    assert school.old.compare(core)==cfg["parent"]
    if not (path/"complete.json").exists():
        school.store(path/"complete.json",complete)
    assert school.load(path/"complete.json")==complete
    print(arm,seed,len(complete),round(time.monotonic()-now,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
