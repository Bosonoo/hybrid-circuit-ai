"""Run either free direct language or the physical three-current desk.

The simulator receives actions, never the direct responses. Its results
are stored in disjoint files and compared offline only after a trial.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import store,digest,atomic
from daybook_cell import DeskWriter,sample,TEMPERATURE
from daybook_cases import (lock,scene,query,caps,subjects,TYPES,INTRO,BRANCHES,TRIALS,name,steps,grade_reply)
from spindle_load import prepared
from refrain_load import fitted
from galley_run import replay,codes,state_distance
from ribbon_screen import Editor,write,save_turn,atlas
from ribbon_port import initialize
from keyway_cell import line

FROZEN="fd5bf28c2ebda08210a87f3dea693246e2edfa8fde9e48f24a36bb35cb76247e"


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in (
        "daybook_run","daybook_cell","daybook_cases","ribbon_screen","ribbon_cell",
        "ribbon_port","ribbon_world","galley_run","galley_cell","keyway_cell",
        "keywayr_cell","keyway_world","refrain_load","spindle_load","spindle_cases","refrain_cases")}


def get(root,arm,i,stage):
    m="once" if arm.startswith("once") else "bare"
    base=arm[len(m):]
    kind="gru" if base=="equalres" else "rc"
    return (fitted if stage=="prior" else prepared)(root,base+str(i),m),kind


def condition(root,stage,arm,i):
    assert arm in TRIALS and stage in ("prior","after","desk") and i in (1,2,3)
    assert FROZEN==lock()
    audit=root/"v2daybookcheck"/("queries"+str(i)+".json")
    r=json.loads(audit.read_bytes())
    assert r["hits"]==0 and r["stamp"]["cases"]==FROZEN and r["stamp"]["seed"]==i
    assert r["stamp"]["program"]==digest(Path(__file__).with_name("daybook_check.py"))
    return dict(arm=arm,seed=i,stage=stage,cases=FROZEN,alphabet=r["stamp"]["alphabet"],
                program=sources(),audit=digest(audit),temperature=TEMPERATURE)


def direct(pair,live,prompt,limit):
    reader,port=pair
    state,rng=live
    pieces=port.encode(codes(prompt))
    assert pieces==reader.tokens(prompt)
    seq=[1,*pieces,3,2]
    if state is None:
        v,s=reader.net(torch.tensor([[0,*seq]]))
    else:
        s=state
        for code in seq:
            v,s=reader.net(torch.tensor([[code]]),s)
    words=[]
    blocked=0
    for j in range(limit):
        scores=v[0,-1]
        k,rng=sample(scores,rng,port.mask)
        blocked+=int(not bool(port.mask[scores.argmax()]))
        v,s=reader.net(torch.tensor([[k]]),s)
        if k==3:
            break
        words.append(k)
    done=k==3
    msg=reader.decode(words)
    assert msg.isascii() and all(c=="\n" or 32<=ord(c)<127 for c in msg)
    return (s,rng),msg,dict(draws=j+1,submitted=int(done),blocked=blocked,exhausted=int(not done),
                            clean=int(done),text=sha256(msg.encode()).hexdigest(),ink=len(msg))


def visit(folder,actor,bank,mode,d,seed):
    physical=bank is not None
    evidence=[]
    def birth():
        return actor.birth() if physical else (None,initialize(seed))

    def do(live,part):
        label=name(mode,d,part)
        if live is None:
            evidence.append(dict(part=part,missing=1))
            return None
        q=query(d,mode,part)
        limit,cap=caps(mode,part)
        t0=time.monotonic()
        if physical:
            case=scene(d,mode,part)
            world=Editor(bank,case,q)
            seen=line(actor.w,world.frame(),68)
            ready=bool(seen is not None and np.array_equal(seen,codes(q)))
            # There is deliberately no access to the separate language control.
            new,tape,r=write(actor,live,world,cap,label,limit)
            text=world.text
            assert text.isascii()
            r.update(read=int(ready),delay=world.delay,scene=case["scene"],face=case["face"],
                     double=world.double,exact_send=int(world.done and world.send==text),
                     raw_pressure=int(np.count_nonzero(tape[:,2]>=.65)),raw_motion=int(np.count_nonzero(np.linalg.norm(tape[:,:2],axis=1)>.1)))
            r["clean"]=int(r["clean"] and not world.double and r["retries"]==r["dropped"]
                           and r["exact_send"] and ready and new.opening)
        else:
            new,text,r=direct(actor,live,q,limit)
        reply=dict(text=text,reason="end" if r["submitted"] else "limit")
        r.update(part=part,mode=mode,index=d["index"],prompt=sha256(q.encode()).hexdigest(),
                 cap=cap,limit=limit,seconds=time.monotonic()-t0,
                 correct=grade_reply(d,mode,part,reply))
        if physical:
            save_turn(folder,label,r,tape,text)
        else:
            p=folder/(label+".private")
            if p.exists():
                assert p.read_text(encoding="ascii")==text
            else:
                atomic(p,lambda dest:dest.write_bytes(text.encode("ascii")))
            f=folder/(label+".json")
            if f.exists():
                prev=json.loads(f.read_bytes())
                assert prev==dict(r,seconds=prev["seconds"])
            else:
                store(f,r)
        evidence.append(dict(part=part,missing=0,source=digest(folder/(label+".json"))))
        return new if r["clean"] else None

    if mode=="short":
        for part in TYPES:
            do(birth(),part)
    live=birth()
    for part in INTRO:
        live=do(live,part)
    for group in BRANCHES:
        s=replay(live)
        if live is not None:
            if physical:
                assert state_distance(s.language,live.language)==0 and torch.equal(s.rng,live.rng)
                assert all(np.array_equal(x,y) for x,y in zip(s.memory,live.memory,strict=True))
            else:
                assert state_distance(s[0],live[0])==0 and torch.equal(s[1],live[1])
        for suffix in ("ack","prop","name"):
            s=do(s,group+"_"+suffix)
    assert tuple(e["part"] for e in evidence)==steps(mode)
    return evidence


@torch.inference_mode()
def run(root,stage,arm,i,portion,start=0,stop=12):
    assert 0<=start<stop<=12 and (stage!="prior" or portion=="short")
    cfg=condition(root,stage,arm,i)
    (reader,port,origin),kind=get(root,arm,i,stage)
    assert origin["alphabet"]==cfg["alphabet"]
    cfg["model"]=origin
    if stage=="desk":
        actor=DeskWriter(root,i,kind,reader.net,port)
        bank,stamp=atlas(root)
        cfg.update(hand=actor.proof,bank=stamp)
    else:
        actor,bank=(reader,port),None
    dest=root/("v2daybook"+stage+arm+str(i))
    dest.mkdir(exist_ok=True)
    receipt=dest/"settings.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())==cfg
    else:
        store(receipt,cfg)
    for d in subjects():
        j=d["index"]
        if j<start or j>=stop or (portion=="long" and j):
            continue
        target=dest/(portion+str(j).zfill(2)+".json")
        if target.exists():
            data=json.loads(target.read_bytes())
            assert data["config"]==digest(receipt) and len(data["evidence"])==len(steps(portion))
            continue
        t0=time.monotonic()
        e=visit(dest,actor,bank,portion,d,i)
        item=dict(config=digest(receipt),evidence=e,seconds=time.monotonic()-t0)
        store(target,item)
        print(dest.name,portion,j,len(e),sum(a["missing"] for a in e),round(item["seconds"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=("prior","after","desk"))
    p.add_argument("arm",choices=TRIALS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("portion",choices=("short","long"))
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=12)
    a=p.parse_args()
    run(a.root,a.stage,a.arm,a.seed,a.portion,a.start,a.stop)
