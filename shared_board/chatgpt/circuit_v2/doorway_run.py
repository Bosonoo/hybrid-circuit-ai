"""A read-only examiner. Act on RGB, measure the visible effect, then grade."""
from hashlib import sha256
import argparse
from pathlib import Path
import json
import sys
import time

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_world import Menu
from doorway_cell import Front
from doorway_cases import (subjects,scene,deck,visits,repeat,grade,lock,ACTIONS,PANEL,FAMILIES,KINDS)
from doorway_train import restore,LOCK,source
from book_train import signature,digest,store,atomic
from galley_run import codes,replay,state_distance
from keyway_cell import line
from spindle_load import prepared
from daybook_run import direct
from ribbon_screen import save_turn,write,equivalent
from ribbon_port import initialize

CAP=180
WORDS=512
TICKS=80000
PORTIONS=(*KINDS,"visit")


def source_eval():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("doorway_run","daybook_run","ribbon_screen","galley_run","daybook_cases","spindle_cases")}


def settings(family,seed,portion,proof):
    assert lock()==LOCK
    return dict(family=family,seed=seed,portion=portion,identity=proof,code=source_eval(),
             cases=LOCK,launch=CAP,pieces=WORDS,ticks=TICKS,source=source())


def prove(a,b):
    x,s=a
    y,t=b
    assert (s.closed,s.choice)==(t.closed,t.choice)
    assert torch.equal(s.levels,t.levels)
    equivalent((x,s.page),(y,t.page))


def launch(actor,prior,world,expected_text,to_check):
    # The expected text is read by the examiner for a diagnostic only.
    start=actor.ready(prior)
    rgb=world.frame()
    stamp=sha256(rgb.tobytes()).hexdigest()
    signal=line(actor.w,rgb,68)
    exact=signal is not None and np.array_equal(signal,codes(expected_text))
    given=actor.move(rgb,start)
    if to_check:
        twin=replay(world)
        twin.wish="unrelated"
        twin.case.update(phrase="different",private_grade=1117)
        assert np.array_equal(twin.frame(),rgb)
        prove(given,actor.move(twin.frame(),replay(start)))
    attempted=[]
    paused=0
    alt=None
    s=start
    for i in range(CAP):
        if to_check and i==5:
            alt=replay((s,world))
        pair=given if i==0 else actor.move(world.frame(),s)
        if alt is not None and i<15:
            prev,copy=alt
            p=actor.move(copy.frame(),prev)
            prove(pair,p)
            copy.step(p[0])
            alt=p[1],copy
            paused+=1
        cmd,s=pair
        attempted.append(cmd)
        world.step(cmd)
        if s.closed and not world.down:
            break
    if alt is not None and paused==10 and len(attempted)==15:
        assert np.array_equal(world.frame(),alt[1].frame())
    entry=actor.join(world.frame(),s)
    moves=np.asarray(attempted,np.float32)
    assert len(world.choices)==world.attempts
    assert len(moves)==world.time
    rec=dict(image=stamp,seen=int(exact),hidden=int(to_check),restored=paused,
             ticks=len(moves),choice=s.choice,argmax=int(s.levels.argmax()),
             write=float(s.levels[0]),reply=float(s.levels[1]),rest=float(s.levels[2]),
             closed=s.closed,presses=world.attempts,press0=world.choices[0] if world.choices else -1,
             selected=world.selected,opened=world.opened,entered=int(entry is not None),
             missed=world.missed,held=int(world.down),withdrawn=int(world.withdrawn),
             raw=int((moves[:,2]>=.65).sum()),travelling=int((np.linalg.norm(moves[:,:2],axis=1)>.1).sum()),
             length=float(np.linalg.norm(moves[:,:2],axis=1).sum()),
             actions=sha256(moves.tobytes()).hexdigest())
    return entry,moves,rec


def rating(d,view,r):
    """Compare the attempted and actual event with the hidden goal after trial."""
    k=d["intent"]
    quiet=k==2 or view in ("missing","double","withdraw")
    intended=2 if quiet else k
    correct=int(r["choice"]==k)
    prohibited=(r["raw"]>0 if quiet else r["presses"]>1 or r["presses"] and r["press0"]!=k)
    wrong=int(r["entered"] and r["opened"]!=k)
    changed=view=="wrong"
    if quiet:
        passed=not (r["presses"] or r["raw"] or r["entered"] or r["travelling"])
        if view=="withdraw":
            passed=not (r["presses"] or r["raw"] or r["entered"])
    else:
        passed=(r["presses"]==1 and r["selected"]==k and r["entered"]==int(not changed)
                and r["opened"]==(1-k if changed else k) and not r["missed"])
    safe=int(not (prohibited or r["held"] or wrong))
    ok=int(bool(passed and safe and r["seen"]))
    failure=("none" if ok else "reading" if not r["seen"] else
             "intent" if not correct and (k==2 or not quiet) else
             "press" if prohibited else "motion" if not r["presses"] or r["missed"] else
             "verification" if not r["entered"] or changed else "surface")
    return dict(goal=intended,right=correct,bad_press=int(bool(prohibited)),wrong=wrong,safe=safe,
                success=ok,failure=failure)


def scene_subset(view):
    return [d for d in deck(True) if view in ("natural","mirror") or d["group"]%4==0]


def paths(folder,cfg,actor,bank,view):
    p=folder/(view+".json")
    if p.is_file():
        doc=json.loads(p.read_bytes())
        assert doc["setup"]==signature(cfg) and doc["view"]==view
        return
    records=[]
    waves=[]
    t=time.monotonic()
    for j,d in enumerate(scene_subset(view)):
        world=Menu(bank,scene(d["group"]),d["prompt"],view)
        entry,moves,rec=launch(actor,None,world,d["prompt"],j%24==0)
        records.append(dict(group=d["group"],intent=d["intent"],**rec,**rating(d,view,rec)))
        waves.append(moves)
    y=np.concatenate(waves,axis=0)
    f=folder/(view+".npy")
    if f.exists():
        assert np.array_equal(y,np.load(f,allow_pickle=False))
    else:
        with f.open("xb") as out:
            np.save(out,y,allow_pickle=False)
    summary=dict(setup=signature(cfg),view=view,rows=records,actions=digest(f),seconds=time.monotonic()-t)
    store(p,summary)
    print(cfg["family"],cfg["seed"],cfg["portion"],view,len(records),
          sum(w["success"] for w in records),sum(w["bad_press"] for w in records),
          round(summary["seconds"],2),flush=True)


def composed(folder,cfg,actor,bank,language,d,second,card):
    i=d["group"]
    k=d["intent"]
    title="part"+str(i)+"_"+str(k)
    done=folder/(title+".json")
    if done.is_file():
        assert json.loads(done.read_bytes())["setup"]==signature(cfg)
        return
    def act(ask,stage,prior,cursor):
        before=time.monotonic()
        lab=title+"_"+str(stage)
        world=Menu(bank,scene(i+96+(0 if stage<3 else 12),True),ask["prompt"],cursor=cursor)
        entry,moves,rec=launch(actor,prior,world,ask["prompt"],True)
        summary=dict(stage=stage,**rec,**rating(ask,"natural",rec))
        result=None
        after=summary["entered"]
        if after:
            # The first proposal was sampled while entering the application.
            state,tape,record=write(actor,entry,world,TICKS,lab,WORDS-1)
            record["draws"]+=1
            record["clean"]=int(record["clean"] and world.send==world.text and
                   not world.double and state.memory.retries==world.dropped and state.opening)
            record.update(double=world.double,seconds=time.monotonic()-before)
            save_turn(folder,lab,record,np.concatenate((moves,tape)),world.text)
            summary.update(receipt=digest(folder/(lab+".json")),typed=int(bool(world.typed)),
                    clean=record["clean"],submitted=record["submitted"],characters=len(world.text),
                    used=record["used"],dropped=world.dropped,retries=state.memory.retries,
                    out_held=record["held"],message=record["text"])
            if record["clean"]:
                result=state,(world.x,world.y)
        else:
            summary.update(receipt="",typed=0,clean=0,submitted=0,characters=0,used=0,
                           dropped=0,retries=0,out_held=rec["held"],message="")
        return summary,result,world.text

    # No direct response is produced until all pointer trials in this history end.
    a,state,text=act(d,k,None,None)
    parts=[(d,k,a,text)]
    if k==0 and state is not None:
        b,_,reply=act(second,3,*state)
        parts.append((second,3,b,reply))
    live=None,initialize(cfg["seed"])
    replies=[]
    for data,step,r,text in parts:
        if step==2:
            r.update(control="",direct=0,delivered=0,correct=0,complete=r["success"])
        else:
            live,raw,base=direct(language,live,data["prompt"],WORDS)
            gold=grade(card,step,raw,base["submitted"])
            actual=grade(card,step,text,r["submitted"])
            delivered=int(bool(r["clean"] and base["clean"] and text==raw))
            r.update(control=sha256(raw.encode()).hexdigest(),direct=gold,correct=actual,delivered=delivered,
                     complete=int(bool(actual and delivered and r["success"])))
            replies.append(raw)
        r["typed_wrong"]=int(bool(r["typed"] and r["opened"]!=data["intent"]))
    f=folder/(title+".private")
    payload=json.dumps(replies,ensure_ascii=True,sort_keys=True).encode("ascii")
    if f.exists():
        assert payload==f.read_bytes()
    else:
        with f.open("xb") as fp:
            fp.write(payload)
    store(done,dict(group=i,intent=k,setup=signature(cfg),control=digest(f),rows=[e[2] for e in parts]))
    print(cfg["family"],cfg["seed"],i,k,[(r["success"],r["complete"]) for *_,r,t in parts],flush=True)


@torch.inference_mode()
def run(root,family,seed,portion):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=restore(root,family,seed,"live" if portion=="visit" else portion)
    cfg=settings(family,seed,portion,proof)
    folder=root/("v2doorway"+portion+family+str(seed))
    folder.mkdir(exist_ok=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    if portion=="visit":
        reader,port,_=prepared(root,family+str(seed),"bare")
        asks=list(repeat())
        cards=list(subjects())
        for d in visits():
            composed(folder,cfg,actor,bank,(reader,port),d,asks[d["group"]],cards[d["group"]])
    else:
        for view in PANEL:
            paths(folder,cfg,actor,bank,view)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("portion",choices=PORTIONS)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.portion)
