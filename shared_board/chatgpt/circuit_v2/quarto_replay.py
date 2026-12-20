"""Reconstruct simulated events without a language model or movement controller."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from postmark_mount import load
from keyway_world import atlas
from shutter_run import observed,locate
from quarto_run import (subjects,ask,layout,Menu,ALL,OPEN,ENDS,BRANCH,FAMILIES,
    COURSES,KINDS,VIEWS,index,folder,digest,save,signature)


def load_log(p):
    return json.loads(p.read_bytes())


def identity(folder0):
    return dict(settings=digest(folder0/"settings.json"),code=digest(Path(__file__)),
                openings=digest(folder0/"openings.json"))


def review(d,k,view,bank,w,moves,r,cursor=None):
    world=Menu(bank,layout(d,k),ask(d,k)["prompt"],view,cursor)
    assert sha256(world.frame().tobytes()).hexdigest()==r["image"]
    n=r["ticks"]
    assert sha256(moves[:n].tobytes()).hexdigest()==r["actions"]
    for a in moves[:n-1]:
        world.step(a)
    cause="other"
    recovered=0
    if r["closed"]==4:
        pic=world.frame()
        cause="pointer" if locate(pic) is None else observed(w,pic,r["choice"])
        assert cause!="visible"
        # After the failure only, allow the examiner to remove the cursor.
        recovered=int(observed(w,world.render(),r["choice"])=="visible")
    world.step(moves[n-1])
    assert r["selected"]==world.selected and r["opened"]==world.opened
    assert world.attempts==r["presses"] and world.missed==r["missed"]
    assert r["press0"]==(world.choices[0] if world.choices else -1)
    assert world.down==bool(r["held"])
    return world,dict(cause=cause,uncovered=recovered)


def openings(out,bank,w):
    f=out/"openings.json"
    meta=load_log(f)
    moves=np.load(out/"openings.npy",allow_pickle=False)
    n=0
    checks=[]
    cases=[(d,k,v) for d in subjects() for k in OPEN for v in VIEWS]
    for r,(d,k,view) in zip(meta["rows"],cases,strict=True):
        assert (r["i"],r["stage"],r["view"])==(d["i"],k,view)
        _,check=review(d,k,view,bank,w,moves[n:n+r["ticks"]],r)
        n+=r["ticks"]
        checks.append(check)
    assert len(moves)==n
    return checks


def previous(k):
    if k in OPEN:
        return None
    if k=="item":
        return "draft"
    branch,name=k.split("_")
    assert branch in BRANCH
    return "item" if name=="ack" else branch+"_"+ENDS[ENDS.index(name)-1]


def replay(out,d,bank,w,setup):
    f=out/("case"+str(d["i"])+".json")
    summary=load_log(f)
    assert setup==summary["setup"]
    end={None:None}
    checks=[]
    for row,k in zip(summary["rows"],ALL,strict=True):
        assert row["stage"]==k
        parent=previous(k)
        assert bool(row["attempted"])==(parent in end)
        if not row["attempted"]:
            checks.append({})
            continue
        label=index(d,k)
        rec=load_log(out/(label+".json"))
        assert rec["study"]==setup
        moves=np.load(out/(label+".npy"),allow_pickle=False)
        assert sha256(moves.tobytes()).hexdigest()==row["trace"]==rec["trace"]
        assert len(moves)==row["ticks"]+row["used"]
        world,check=review(d,k,"natural",bank,w,moves,rec["decision"],end[parent])
        if row["entered"]:
            assert sha256(world.frame().tobytes()).hexdigest()==rec["first"]
        for a in moves[row["ticks"]:]:
            world.step(a)
        assert (rec["x"],rec["y"])==(world.x,world.y)
        assert (world.done,world.down)==(bool(row["submitted"]),bool(row["pressing"]))
        assert world.text.encode("ascii")== (out/(label+".private")).read_bytes()
        assert row["text"]==sha256(world.text.encode()).hexdigest()
        assert (len(world.text),world.dropped,int(bool(world.typed)))==(row["ink"],row["dropped"],row["written"])
        if row["clean"]:
            assert world.text==world.send and world.done and not world.pending and not world.down
            assert world.dropped==row["retries"] and not world.double and not world.early
            assert world.missed==world.wrong_field==0 and rec["late"]==32 and rec["restart"]
            end[k]=(world.x,world.y)
        checks.append(dict(**check,ticks=world.time,presses=world.attempts,
               typed=world.typed,echo=len(world.history),dropped=world.dropped,
               post=int((moves[-32:]!=0).any()) if world.done else -1))
    return dict(stamp=digest(f),i=d["i"],checks=checks)


def examine(root,family,i,course,only=False):
    bank,ink=atlas(root)
    sensor,info=load(root/"v2keywaylens","lines")
    w=sensor["light"]
    for kind in KINDS:
        out=folder(root,family,i,course,kind)
        cfg=load_log(out/"settings.json")
        proof=dict(**identity(out),eye=info["weights"],font=ink)
        f=out/"replay.json"
        if f.is_file():
            receipt=load_log(f)
            assert receipt["proof"]==proof
        else:
            receipt=dict(proof=proof,rows=openings(out,bank,w))
            save(f,receipt)
        print(kind,family,i,course,sum(r["uncovered"] for r in receipt["rows"]),"uncovered",flush=True)
        if only or kind=="input":
            continue
        for d in subjects():
            p=out/("replay"+str(d["i"])+".json")
            if p.exists():
                assert load_log(p)["proof"]==proof
                continue
            result=replay(out,d,bank,w,signature(cfg))
            save(p,dict(proof=proof,**result))
            print("checked",d["i"],sum(r.get("ticks",0) for r in result["checks"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("course",choices=COURSES)
    p.add_argument("--only",action="store_true")
    a=p.parse_args()
    examine(a.root,a.family,a.seed,a.course,a.only)
