"""PROTAGONIST. Contrast what was requested and what was written in the simulator."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protagonist_cases as task
import authorsdesk_build as direct
import glanceback_build as joint
import serialdesk_run as physical
from serialdesk_run import (checksum,read,keep,digest,signature,files,collect,persist,
       fingerprint,replay_scene)
from collections import defaultdict

LOCK="44e3a952ed8da46ffee119b846bb8ed5779eb24ae0c138680a53b1bdeef5bdc4"
CODE=("glanceback_build","glanceback_cell","protagonist_run","protagonist_cases","authorsdesk_run","authorsdesk_build","authorsdesk_cases",
      "authorsdesk_measure","serialdesk_run","notepad_desk","ribbon_screen","bookplate_cases")


def folder(h,a,i,v):
    return h/("v2protagonist"+v+a+str(i))


def spec(h,a,i,v):
    assert v in ("early","joint")
    assert task.lock()==LOCK and not set(task.ASK)&set(dict(joint.practice()))
    p=(direct if v=="early" else joint).folder(h,a,i)
    assert a in task.old.ACTORS and i in (1,2,3)
    x=read(p/"result.json")
    if v=="early":
        assert x["method"]==digest(p/"method.json")
        assert read(p/"restart.json")==dict(result=digest(p/"result.json"),replay=len(x["receipts"]),restored=1)
    else:
        assert physical.spec(h,a,i)["restored"]==digest(p/"restart.json")
    return dict(actor=a,seed=i,kind=v,protocol=LOCK,codes=files(CODE),reference=digest(p/"restart.json"),
          settings=digest(p/"settings.json"),limit=physical.LIMIT,ticks=physical.EDITOR)


def opening(h,a,i,v,load=read):
    src=(direct if v=="early" else joint).folder(h,a,i)
    starts={}
    for j in (0,1):
        for d in (0,1):
            text,name,prior,ready=physical.baseline(src,j,d,load)
            note=text
            if "check" in prior:
                z=prior["check"]
                if z["record"]["opened"]==0 and z["record"]["submitted"]:
                    note=z["text"]
            submit=prior["intro"]["metrics"]["visit"]
            before=prior["check"]["record"]["review"] if "check" in prior and prior["check"]["state"] else ""
            starts[j,d]=dict(document=note,story=text,prior=prior,name=name,ready=ready,before=before,
                             valid=int(bool(name and submit)))
    return starts


def source(j,d,k,starts):
    x=starts[j,d]
    y=starts[j,1-d]
    doc="" if k=="blank" else y["story"] if k=="swap" else x["document"]
    base=dict(initial=x["ready"],paired=int(x["valid"] and y["valid"] and x["name"]!=y["name"]))
    return x,y,doc,base


def extract(loc,seal,starts,load=read,full=False):
    info=[]
    entries=[]
    totals={}
    for j,d,q in task.SITES:
        found={}
        for k in task.MODES:
            x,y,doc,base=source(j,d,k,starts)
            label=task.key(j,d,q,k)
            path=loc/(label+".json")
            if not x["before"]:
                assert not path.exists()
                continue
            if not path.exists():
                assert not full
                continue
            row=task.message(j,q)
            s,text,_=collect(path,row,load)
            rec=s["record"]
            assert (s["j"],s["d"],s["q"],s["k"])==(j,d,q,k)
            assert s["setup"]==seal and s["source"]==checksum(doc) and s["part"]=="read"
            assert rec["before"]==x["before"]
            assert rec["ticks"]<=physical.EDITOR+360 and rec["delivery"]["draws"]<=physical.LIMIT
            result=text if rec["opened"]==0 and rec["submitted"] else doc
            assert s["screen"]==checksum(result) and not s["state"]
            measure=task.judge(q,rec,text,base["initial"],x,y,j)
            stamp=digest(path)
            assert measure==s["score"]
            totals[label]=stamp
            entries.append(dict(j=j,draw=d,q=q,mode=k,**measure,receipt=stamp,visible=rec["visible"],
                  initial=rec["before"],final=rec["review"],answer=rec["output"],motion=rec["moved"],
                  page=rec["page"],source=s["source"]))
            found[k]=s
        if found:
            refs=list(found.values())
            one=refs[0]
            for t in refs:
                assert t["record"]["visible"]==one["record"]["visible"]
                assert t["start"]==one["start"]
                assert t["record"]["before"]==one["record"]["before"]
                assert t["message"]==one["message"]
            shadow=[found[k] for k in ("own","blank","swap") if k in found]
            if shadow:
                # It cannot anticipate the identity of the hidden document.
                v=shadow[0]["record"]
                for item in shadow:
                    z=item["record"]
                    assert (v["first"],v["initial"])==(z["first"],z["initial"])
                    if v["first"]!=3:
                        assert v["moved"]==z["moved"] and v["output"]==z["output"]
        if len(found)==len(task.MODES) or not x["before"]:
            info.append(task.compare(j,d,q,base,found))
    return entries,info,totals


def receipt(full,location):
    return dict(setup=digest(location/"settings.json"),result=digest(location/"result.json"),
                replay=len(full["hashes"]),outcome=signature(full["table"]))


def pack(events,pairs,index):
    return dict(hashes=index,events=signature(events),pairs=signature(pairs),table=task.aggregate(pairs))


@torch.no_grad()
def run(h,a,i,v,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("pilot","all","restart")
    cfg=spec(h,a,i,v)
    build=direct if v=="early" else joint
    base=build.folder(h,a,i)
    previous,actors,tiles=build.construct(h,a,i)
    assert read(base/"settings.json")==previous
    p=folder(h,a,i,v)
    p.mkdir(exist_ok=True)
    setup=keep(p/"settings.json",cfg)
    start=opening(h,a,i,v)
    again=phase=="restart"
    begin=time.monotonic()
    for n,(j,d,q,k) in enumerate(task.EDGES[::-1] if again else task.EDGES,1):
        if phase=="pilot" and n>5:
            break
        row=task.message(j,q)
        x,y,doc,meta=source(j,d,k,start)
        path=p/(task.key(j,d,q,k)+".json")
        if not x["before"] or path.exists() and not again:
            continue
        if again:
            assert path.exists()
        carry=physical.seed(x["prior"])
        assert carry is not None and fingerprint(carry[0])==x["before"]
        actor=actors[k if k in ("deny","forced") else "own"]
        finished,paper,text,tape,rec=physical.perform(actor,tiles,row,"read",carry,doc)
        assert fingerprint(carry[0])==rec["before"]==x["before"]
        cursor,verified=replay_scene(tiles,row,"read",carry[1],doc,tape,rec,text)
        assert verified==paper
        if finished is not None:
            if v=="joint":
                assert torch.equal(carry[0].language[-2][0][:,:16*192],finished[0].language[-2][0][:,:16*192])
            assert cursor==finished[1] and fingerprint(finished[0])==rec["review"]
        store=persist(path,text,tape,False,finished)
        score=task.judge(q,rec,text,meta["initial"],x,y,j)
        packet=dict(**store,setup=setup,j=j,d=d,q=q,k=k,part="read",message=checksum(row["read"]),
                    start=list(carry[1]),record=rec,score=score,source=checksum(doc),screen=checksum(paper))
        keep(path,packet)
        if n%10==0:
            print(a,i,phase,n,round(time.monotonic()-begin,1),flush=True)
    full=phase!="pilot"
    events,rows,index=extract(p,setup,start,full=full)
    if full:
        out=pack(events,rows,index)
        if again:
            assert read(p/"result.json")==out
        keep(p/"result.json",out)
        if again:
            keep(p/"restart.json",receipt(out,p))
        print(a,i,phase,len(events),out["table"]["draft"]["hit"],out["table"]["request"]["hit"],out["table"]["complete"],out["table"]["transfer"],flush=True)
    else:
        print("pilot",len(events),len(rows))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
