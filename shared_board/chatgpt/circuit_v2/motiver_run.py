"""MOTIVER. Crossed orders are evaluated independently. Same masked visual state in both."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from motiver_train import FAMILIES,FIRST,LOCK,THRESHOLD,lock,restore,signature,setup,store,digest,load
from motiver_cases import decks,held
from motive_train import first,stimuli
from bookplate_run import equal,atomic,codes
from bookplate_world import Reading
from bookplate_cell import H,optical,last_voltage
from canopy_run import trial

PHASES=("before","after")
PANELS=("opposed","held","prior","aside")


def settings(family,i,origin):
    return dict(family=family,seed=i,origin=origin,runner={k:digest(Path(__file__).with_name(k+".py"))
                  for k in ("motiver_run","canopy_run","canopy_cell","motive_run","bookplate_run")},
                lock=LOCK,panels=list(PANELS),threshold=THRESHOLD,rule="last",channels=H)


def levels(actor,v,m):
    scaled=actor.net.goal(v,m,"select").softmax(-1)
    empty=v.clone()
    empty[...,H:2*H]=0.
    cut=actor.net.goal(empty,m,"select").softmax(-1)
    return scaled,cut


def act(s):
    return int(s.argmax()) if float(s.max())>=THRESHOLD else 2


def menu(actor,bank,stage,examples):
    x,m,proof=stimuli(actor,bank,stage,examples)
    raw,zero=levels(actor,x,m)
    return [dict(index=j,group=d["group"],intent=d["intent"],style=d["style"] if stage=="aside" else stage,
             choice=act(u),levels=u.tolist(),zero=v.tolist(),empty=act(v)) for j,(d,u,v)
             in enumerate(zip(examples,raw,zero,strict=True))],proof


def measure(actor,bank,d):
    observation=Reading(bank,d["case"].copy(),d["prompt"])
    frame=observation.frame()
    seen,tokens=first(actor,frame)
    good=int(np.array_equal(seen,codes(d["prompt"])))
    assert good
    # An opaque alternative environment has different history but identical visible request.
    twin=Reading(bank,d["case"].copy(),d["prompt"],"Private hidden substitute")
    twin.case.update(target="not the original")
    assert np.array_equal(twin.frame(),frame)
    start=actor.take(frame,actor.ready(None))
    empty=np.zeros(3,np.float32)
    equal((empty,start),(empty,actor.take(twin.frame(),actor.ready(None))))
    x=tokens[None]
    net=actor.net.net
    v,_=last_voltage(net,x,net.initial(1))
    active=optical(net,actor.net.reader.shape,x,v,"live")
    current,cut=levels(actor,active,x>=8)
    assert torch.equal(current[0],start.light) and act(current[0])==start.first
    stamp=sha256(frame.tobytes()).hexdigest()
    row=dict(index=d["index"],group=d["group"],intent=d["intent"],seen=good,screen=stamp,
             choice=start.first,hidden=1,levels=current[0].tolist(),empty=act(cut[0]),zero=cut[0].tolist(),
             bag=signature(sorted(tokens.tolist())),length=len(tokens))
    actions,detail=trial(actor,bank,start,d,"new","last")
    return actions,dict(**row,**detail)


@torch.inference_mode()
def run(root,family,i,phase,panels):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,proof=restore(root,family,i,phase)
    cfg=settings(family,i,proof)
    where=root/("v2motiver"+phase+family+str(i))
    where.mkdir(exist_ok=True)
    if not (where/"settings.json").exists():
        store(where/"settings.json",cfg)
    assert load(where/"settings.json")==cfg
    data=held()
    data.update(decks())
    for stage in panels:
        target=where/(stage+".json")
        trace=where/(stage+".npy")
        if target.exists():
            r=load(target)
            assert r["setup"]==signature(cfg)
            if r["trace"]:
                assert digest(trace)==r["trace"]
            continue
        tick=time.monotonic()
        tape=[]
        checksum=""
        extra={}
        if stage in ("opposed","held"):
            rows=[]
            for d in data[stage]:
                x,detail=measure(actor,bank,d)
                tape.append(x)
                rows.append(detail)
            acts=np.concatenate(tape)
            if not trace.exists():
                def save(path):
                    with path.open("xb") as out:
                        np.save(out,acts,allow_pickle=False)
                atomic(trace,save)
            assert np.array_equal(np.load(trace,allow_pickle=False),acts)
            checksum=digest(trace)
        else:
            rows,extra=menu(actor,bank,stage,data[stage])
        store(target,dict(stage=stage,setup=signature(cfg),seconds=time.monotonic()-tick,
                           trace=checksum,extra=extra,rows=rows))
        print(family,i,phase,stage,len(rows),round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--panels",nargs="+",choices=PANELS,default=PANELS)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.phase,a.panels)
