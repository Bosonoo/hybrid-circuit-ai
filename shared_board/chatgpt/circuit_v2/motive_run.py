"""Score first decisions and then real simulated menu presses. No teacher steering."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import time
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from bookplate_run import (line,codes,history,file_groups,store,digest,signature,identity,atomic,
        BOUNDS,MOTION,Reading,replay,equal,prepared,sealed)
from motive_train import (LOCK,FAMILIES,COURSES,RULES,lock,restored,source,stimuli,load,setup,FIRST)
from motive_cases import held,world

from bookplate_run import VIEWS,return_request,encounter,restore_state,perform

STAGES=("menu","book","visit","erase","review")


def settings(family,seed,phase,proof):
    return dict(family=family,seed=seed,kind="live",portion=phase,origin=proof,seal=LOCK,
        input=source(),code=dict(identity(),motive_run=digest(Path(__file__))),
        motion=MOTION,bounds={k:list(v) for k,v in BOUNDS.items()})


def choice_run(actor,bank,d,split):
    w=Reading(bank,world(split,d),d["prompt"])
    state=actor.ready(None)
    first=w.frame()
    twin=replay(w)
    twin.wish="unrelated surface"
    twin.content="Different hidden sentence."
    twin.changed=True
    twin.case.update(expected="something else")
    assert np.array_equal(first,twin.frame())
    equal(actor.move(first,state),actor.move(twin.frame(),replay(state)))
    stamp=sha256(first.tobytes()).hexdigest()
    q=line(actor.w,first,68)
    read=int(q is not None and np.array_equal(q,codes(w.message)))
    start=0
    actions=[]
    duplicate=0
    for tick in range(MOTION):
        if tick==4:
            prior_state=replay(state)
            alt=replay(w)
        signal,state=actor.move(w.frame(),state)
        actions.append(signal)
        if 4<=tick<14:
            alt_signal,prior_state=actor.move(alt.frame(),prior_state)
            equal((signal,state),(alt_signal,prior_state))
            alt.step(alt_signal)
            duplicate+=1
        w.step(signal)
        if w.edge==1 and not start:
            start=tick+1
        if not w.down and (state.closed or start):
            break
    data=np.asarray(actions,dtype=np.float32)
    assert len(w.choices)==w.attempts<=1
    row=dict(group=d["group"],intent=d["intent"],initial=state.light.tolist(),choice=state.first,
          stamp=stamp,seen=read,restored=duplicate,hidden=1,held=int(w.down),first=start,
          moves=len(data),choice_id=w.choices[0] if w.choices else -1,accesses=w.visits,
          opened=w.opened,missed=w.missed,actions=sha256(data.tobytes()).hexdigest())
    return data,row


def first_panel(folder,cfg,actor,bank,split,rows):
    if sealed(folder,split,cfg):
        return
    begin=time.monotonic()
    signal,m,proof=stimuli(actor,bank,split,rows)
    gate=actor.net.goal
    totals=gate.charge(signal,m)
    current=gate.read(totals,actor.net.method).softmax(1)
    spread=gate.read(totals,"spread").softmax(1)
    cases=[]
    motion=[]
    for j,(d,score,flat) in enumerate(zip(rows,current,spread,strict=True)):
        record=dict(index=j,group=d["group"],intent=d["intent"],raw=score.tolist(),spread=flat.tolist())
        if split!="aside":
            x,extra=choice_run(actor,bank,d,split)
            error=float(abs(torch.tensor(extra["initial"])-score).max())
            # Always retain the exact single-world choice for scoring.
            assert error<.0005
            motion.append(x)
            record.update(**extra,error=error)
        cases.append(record)
    checksum=""
    if motion:
        path=folder/(split+".npy")
        tape=np.concatenate(motion)
        if not path.exists():
            def put(f):
                with f.open("xb") as stream:
                    np.save(stream,tape,allow_pickle=False)
            atomic(path,put)
        assert np.array_equal(np.load(path,allow_pickle=False),tape)
        checksum=digest(path)
    store(folder/(split+".json"),dict(setup=signature(cfg),split=split,proof=proof,rows=cases,
                                             trace=checksum,seconds=time.monotonic()-begin))
    print(cfg["family"],cfg["seed"],cfg["origin"]["study"],actor.net.method,
          split,len(cases),round(time.monotonic()-begin,1),flush=True)


def reexamine(actor,bank,folder,cfg):
    earlier=folder.with_name("v2motivevisitbalancedselect"+cfg["family"]+str(cfg["seed"]))
    prior=json.loads((earlier/"settings.json").read_bytes())
    assert prior==dict(cfg,portion="visit")
    for i in range(12):
        base="read"+str(i)
        if sealed(folder,base,cfg):
            continue
        trial="visit"+str(i)
        link=json.loads((earlier/(trial+".json")).read_bytes())
        assert link["setup"]==signature(prior)
        parts={}
        if link["state"] is not None:
            restore_file=earlier/(trial+".pt")
            assert digest(restore_file)==link["state"]
            query=return_request(i)
            for view in VIEWS:
                n=(i+2)%12 if view=="other" else i
                body=(earlier/("visit"+str(n)+"_0.private")).read_bytes().decode("ascii")
                if view=="hidden":
                    body=""
                tag=base+"_"+view
                carry=restore_state(restore_file)
                _,_,parts[tag]=perform(actor,bank,folder,tag,query["prompt"],encounter(i+16),body,carry,"file")
        store(folder/(base+".json"),dict(setup=signature(cfg),group=i,parts=parts,source=link["state"]))
        print(cfg["family"],cfg["seed"],cfg["kind"],"review",i,len(parts),flush=True)


@torch.inference_mode()
def run(root,family,seed,phase,style,method):
    setup("cpu",FIRST+seed)
    assert lock()==LOCK
    if phase!="menu":
        assert (style,method)==("balanced","select")
    actor,bank,proof=restored(root,family,seed,style,method)
    cfg=settings(family,seed,phase,proof)
    folder=root/("v2motive"+phase+style+method+family+str(seed))
    folder.mkdir(exist_ok=True)
    path=folder/"settings.json"
    if not path.is_file():
        store(path,cfg)
    assert load(path)==cfg
    if phase=="menu":
        for split,rows in held().items():
            first_panel(folder,cfg,actor,bank,split,rows)
    elif phase=="review":
        reexamine(actor,bank,folder,cfg)
    elif phase in ("book","erase"):
        actor.net.clear=phase=="erase"
        file_groups(actor,bank,folder,cfg)
    else:
        reader,port,_=prepared(root,family+str(seed),"bare")
        history(actor,bank,folder,cfg,(reader,port))
    marker=folder/"complete.json"
    if not marker.exists():
        store(marker,dict(setup=signature(cfg)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=STAGES)
    p.add_argument("course",choices=COURSES)
    p.add_argument("rule",choices=RULES)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.phase,a.course,a.rule)
