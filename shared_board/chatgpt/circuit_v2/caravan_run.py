"""CARAVAN. Keep optical choices, free pen traces and tests of alternate starts separate."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import caravan_train as school
from caravan_world import Trip
from caravan_cases import examples,sign,audit
from caravan_cell import RULES,observe,projection
from frieze_cell import LIMIT,Hand
from frieze_fit import mark,receipt,load,write
from frieze_run import draw,grade
from quarters_train import raw_weights

VIEWS=("fresh","known","reverse","cut")


def sources():
    return {n:receipt(n) for n in ("caravan_run","caravan_cell","caravan_cases","caravan_world",
            "frieze_cell","frieze_grade","frieze_run","penname_world","penname_cell","keyway_world","keyway_cell")}


def ink(hand,choice,w,index):
    q=projection(choice)
    if q is None:
        zero=np.zeros(3,np.float32)
        for j in range(LIMIT):
            w.step(zero)
        return np.zeros((LIMIT,3),np.float32),dict(starts=[],restored=0,released=0,
                failed=0,slot=0,test=index%6)
    return draw(hand,hand.start(q),w,index%6)


def carry(tail,cell):
    a=[]
    def collect(x):
        if isinstance(x,(tuple,list)):
            for v in x:
                collect(v)
        elif torch.is_tensor(x):
            a.append(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x):
                collect(x[k])
        elif x is not None:
            raise TypeError(type(x))
    collect((tail,cell))
    return mark(b"".join(a))


def route(actor,bank,model,rule,d,cut):
    w=Trip(bank,d["layout"],d["face"],d["prompt"])
    rgb=w.frame()
    choice,tail,cell,line=observe(actor,model,rgb,rule,cut)
    row=dict(frame=mark(rgb.tobytes()),choice=list(choice),read=int(np.array_equal(line,school.codes(d["prompt"]))),
             bytes=0 if line is None else len(line),state=carry(tail,cell))
    return row,w,(tail,cell)


@torch.no_grad()
def visit(actor,bank,model,rule,hand,view,d):
    row,w,held=route(actor,bank,model,rule,d,view=="cut")
    if d["index"]==0:
        # Changing all latent labels cannot change even the unrounded state.
        twin=dict(d,intent=1-d["intent"],order=d["order"][::-1],traveller=(1+d["traveller"])%6,
                 contacts=d["contacts"][::-1],index=47)
        b,_,_=route(actor,bank,model,rule,twin,view=="cut")
        assert row==b
    row.update(index=d["index"],intent=d["intent"],view=view,cases=sign(d))
    if view!="fresh":
        return row,None
    tape,e=ink(hand,row["choice"],w,d["index"])
    assert row["state"]==carry(*held)
    parts,result,y=grade(d["layout"],d["contacts"],tape,e["starts"],e["failed"])
    assert w.pen==y.pen and w.down==y.down and w.presses==y.presses and (w.x,w.y)==(y.x,y.y)
    row.update(**e,parts=parts,result=result,trace=mark(tape.tobytes()),
        image=mark(w.image.tobytes()),motion=int(np.any(tape)),contact=int((tape[:,2]>=.65).any()))
    return row,tape


def save(folder,name,tape):
    path=folder/(name+".npy")
    if not path.exists():
        with path.open("xb") as f:
            np.save(f,tape,allow_pickle=False)
    assert np.array_equal(tape,np.load(path,allow_pickle=False))


def case(view):
    return list(examples("fresh" if view=="cut" else view))


def execute(root,family,seed,rule,views=VIEWS):
    school.setup("cpu",school.FIRST+seed)
    assert sign(audit())==school.LOCK
    actor,bank,model,origin=school.restored(root,family,seed,rule)
    weights,cfg=load(root,seed)
    hand=Hand(weights,seed)
    parent=root/("v2caravan"+rule+family+str(seed))
    parent.mkdir(exist_ok=True)
    settings=dict(family=family,seed=seed,rule=rule,lock=school.LOCK,
        model=origin,hand=cfg["sha"],code=sources(),limit=LIMIT)
    write(parent/"settings.json",settings)
    stamp=mark((parent/"settings.json").read_bytes())
    for view in views:
        assert view in VIEWS
        p=parent/view
        p.mkdir(exist_ok=True)
        hashes=[]
        for j,d in enumerate(case(view)):
            t=time.perf_counter()
            name="trial"+str(j)
            path=p/(name+".json")
            if not path.exists():
                row,tape=visit(actor,bank,model,rule,hand,view,d)
                if tape is not None:
                    save(p,name,tape)
                write(path,dict(**row,setting=stamp,seconds=time.perf_counter()-t))
            doc=json.loads(path.read_bytes())
            assert doc["setting"]==stamp and doc["cases"]==sign(d)
            if view=="fresh":
                arr=np.load(p/(name+".npy"),allow_pickle=False)
                assert mark(arr.tobytes())==doc["trace"]
            hashes.append(mark(path.read_bytes()))
            if len(hashes)%24==0:
                print(family,seed,rule,view,len(hashes),flush=True)
        write(p/"complete.json",dict(setting=stamp,receipts=hashes))
    assert raw_weights(model)==origin["weights"]
    assert raw_weights(actor.net.net)==origin["origin"]["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==origin["origin"]["hash"]


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=school.FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("rule",choices=RULES)
    cli.add_argument("--view",choices=VIEWS,nargs="+",default=VIEWS)
    a=cli.parse_args()
    execute(a.root,a.family,a.seed,a.rule,a.view)
