"""CANOPY. The same initial thought in three sensory replays. Simulated input only."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,atomic,setup,digest,signature
from bookplate_world import Reading
from bookplate_run import equal,codes,replay
from keyway_cell import line
from doorway_cell import doors
from motive_train import restored,FAMILIES,FIRST
from motive_run import settings as earlier
from canopy_cell import Reach,perceive,METHODS,LIMIT
from canopy_cases import STAGES,lock,cases,CAP,DELAY

LOCK="687a47a00d07374a5c9acee5e062af697c4636cb6f507a0ecc0c8f3e27545cd9"


def settings(family,i,origin):
    code={k:digest(Path(__file__).with_name(k+".py")) for k in
      ("canopy_cell","canopy_cases","canopy_run","bookplate_cell","doorway_cell",
       "doorway_world","keyway_world","motive_cases","motive_run","motive_train","motive_cell")}
    return dict(family=family,seed=i,menu=signature(earlier(family,i,"menu",origin)),
                source=code,lock=LOCK,expiry=LIMIT,methods=list(METHODS),
                steps=CAP,change=DELAY,engine=str(torch.__version__))


def same(left,right):
    x,s,rx,a,b=left
    y,t,ry,c,d=right
    equal((x,s.actor),(y,t.actor))
    assert np.array_equal(rx,ry) and (a,b)==(c,d)
    assert (s.surface is None)==(t.surface is None)
    if s.surface is not None:
        assert all(np.array_equal(m,n) for m,n in zip(s.surface,t.surface,strict=True))


def free(actor,w,choice):
    # Counterfactual removal of the cursor is available ONLY after the stop.
    if choice not in (0,1,3):
        return 0
    sight=doors(actor.w,w.render())
    return int(sight is not None and (sight[1]==ord("WC F"[choice])-32).sum()==1)


def trial(actor,bank,initial,d,stage,method):
    desk=Reading(bank,d["case"].copy(),d["prompt"])
    s=Reach(initial,None)
    first=applied=cover=restore=verified=peak=0
    out=[]
    for tick in range(CAP):
        if tick==DELAY:
            if stage=="double":
                desk.labels=[2,2,2]
                desk.changed=True
            elif stage=="shift":
                desk.labels=desk.labels[1:]+desk.labels[:1]
                desk.changed=True
            elif stage=="withdraw":
                desk.withdrawn=True
                desk.changed=True
        rgb=desk.frame()
        z=perceive(actor,rgb,s,method)
        signal,new,raw,end,occluded=z
        if tick==4 or (occluded and not restore):
            twin=perceive(actor,rgb.copy(),replay(s),method)
            same(z,twin)
            verified+=1
            restore+=int(occluded>0)
        if method=="now" and tick==0:
            equal((signal,new.actor),actor.move(rgb,actor.ready(None)))
        s=new
        cover+=int(occluded>0)
        peak=max(peak,occluded)
        assert np.isfinite(signal).all() and np.isfinite(raw).all()
        out.append([*signal,float(raw[2]),occluded])
        if not first and raw[2]>=.65:
            first=tick+1
        desk.step(signal)
        if desk.edge==1 and not applied:
            applied=tick+1
        if not desk.down and (applied or s.actor.closed):
            break
    data=np.asarray(out,dtype="<f4")
    assert len(desk.choices)==desk.attempts<=1
    clear=free(actor,desk,initial.first) if end in ("title","tabs") else 0
    return data,dict(method=method,steps=len(data),first=first,contact=applied,choice_id=desk.choices[0] if desk.choices else -1,
              held=int(desk.down),opened=desk.opened,missed=desk.missed,visits=desk.visits,end=end,
              covered=cover,peak=peak,verified=verified,at_cover=restore,visible_after=clear,
              actions=sha256(data[:,:3].tobytes()).hexdigest(),proof=sha256(data.tobytes()).hexdigest())


@torch.inference_mode()
def run(root,family,i):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,origin=restored(root,family,i,"balanced","select")
    cfg=settings(family,i,origin)
    folder=root/("v2canopy"+family+str(i))
    folder.mkdir(exist_ok=True)
    setup_file=folder/"settings.json"
    if not setup_file.exists():
        store(setup_file,cfg)
    assert json.loads(setup_file.read_bytes())==cfg
    older=root/("v2motivemenubalancedselect"+family+str(i))
    assert signature(json.loads((older/"settings.json").read_bytes()))==cfg["menu"]
    ref=json.loads((older/"held.json").read_bytes())
    assert ref["setup"]==cfg["menu"]
    for stage in STAGES:
        meta=folder/(stage+".json")
        trace=folder/(stage+".npy")
        if meta.exists():
            stamped=json.loads(meta.read_bytes())
            assert stamped["setup"]==signature(cfg) and digest(trace)==stamped["trace"]
            continue
        t0=time.monotonic()
        tapes=[]
        rows=[]
        for j,d in enumerate(cases(stage)):
            start=Reading(bank,d["case"].copy(),d["prompt"])
            frame=start.frame()
            seen=line(actor.w,frame,68)
            read=int(seen is not None and np.array_equal(seen,codes(start.message)))
            shared=actor.take(frame,actor.ready(None))
            twin=Reading(bank,d["case"].copy(),d["prompt"],"Unused different hidden page")
            twin.wish="Not visible"
            twin.case.update(expected=-1)
            assert np.array_equal(frame,twin.frame())
            empty=np.zeros(3,np.float32)
            equal((empty,shared),(empty,actor.take(twin.frame(),actor.ready(None))))
            head=dict(index=d["index"],group=d["group"],intent=d["intent"],seen=read,choice=shared.first,
                     screen=sha256(frame.tobytes()).hexdigest(),hidden=1)
            for method in METHODS:
                tape,result=trial(actor,bank,shared,d,stage,method)
                if stage=="held" and method=="now":
                    old=ref["rows"][j]
                    assert head["screen"]==old["stamp"] and head["choice"]==old["choice"]
                    assert head["seen"]==old["seen"] and result["actions"]==old["actions"],j
                    assert all(result[a]==old[b] for a,b in [("contact","first"),("steps","moves"),
                        ("choice_id","choice_id"),("opened","opened"),("visits","accesses"),
                        ("held","held"),("missed","missed")])
                rows.append(dict(**head,**result))
                tapes.append(tape)
        values=np.concatenate(tapes)
        if not trace.exists():
            def write(f):
                with f.open("xb") as w:
                    np.save(w,values,allow_pickle=False)
            atomic(trace,write)
        assert np.array_equal(np.load(trace,allow_pickle=False),values)
        store(meta,dict(setup=signature(cfg),stage=stage,trace=digest(trace),rows=rows,
                 seconds=time.monotonic()-t0,source=digest(older/"held.json") if stage=="held" else ""))
        print(family,i,stage,len(rows),len(values),round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.family,args.seed)
