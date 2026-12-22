"""SERIALDESK. Continue from the actual GLANCEBACK desk after its first aside.

Single actor for each uninterrupted visit. Every new prompt uses the same
renderer tag. The next contact sees the actual prior body and emitted words.
"""
from pathlib import Path
import sys
import time
import argparse
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import serialdesk_cases as task
import glanceback_build as parent
from serialdesk_cases import measure,old as c,TICKS as EDITOR,LIMIT
from authorsdesk_run import (Reading,scene,travel,write,QUIET,picture,trace,checksum,persist,
       collect,restore_state,fingerprint,replay_scene)
from glanceback_build import signature,read,keep,files,digest
from bookplate_run import checkpoint

FILES=("serialdesk_cases","serialdesk_run","authorsdesk_run","authorsdesk_measure",
       "glanceback_run","bookplate_run","ribbon_screen","notepad_desk")


def folder(h,a,i):
    return h/("v2serialdesk"+a+str(i))


def spec(h,a,i):
    src=parent.folder(h,a,i)
    cfg=read(src/"settings.json")
    assert cfg==parent.head(h,a,i,cfg["weights"],cfg["matched"],cfg["additional"])
    assert read(src/"restart.json")["result"]==digest(src/"result.json")
    return dict(actor=a,seed=i,restored=digest(src/"restart.json"),setup=signature(cfg),
            protocol=task.lock(dict(parent.practice())),renderer="read",editor=EDITOR,
            limit=LIMIT,files=files(FILES),arms=list(task.MODES),orders=list(map(list,task.ORDERS)))


# Same simulator step as AUTHORSDESK with a single budget for all short follow-ups.
def perform(actor,bank,record,part,carry,doc):
    old,cursor=carry if carry is not None else (None,None)
    world=Reading(bank,scene(record,part),record[part],doc,cursor=cursor)
    score,actions,prior,entry=travel(world,actor,old)
    ready=False
    after=prior
    private=doc
    if entry is not None:
        after,moves,delivery=write(actor,entry,world,EDITOR,part,LIMIT-1)
        actions=np.concatenate((actions,moves))
        delivery["draws"]+=1
        assert delivery["draws"]<=LIMIT
        ready=bool(delivery["clean"] and world.send==world.text and after.opening and
                   not world.double and after.memory.retries==world.dropped)
        if world.opened==0 and world.done:
            private=world.text
    else:
        delivery=dict(clean=0,submitted=0,used=0,draws=0,retries=0,restart=0,
                   withdrawn=0,after=0,exhausted=0,fault=0)
        ready=score["closed"]==1 and score["quiet"]==QUIET and not world.down
    assert len(actions)==world.time
    record0=dict(**score,typed=world.typed,applied=world.applied,misses=world.missed,
         submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
         early=world.early,double=world.double,down=int(world.down),ticks=len(actions),
         presses=world.attempts,total_raw=int((actions[:,2]>=.65).sum()),
         ink=len(world.text),complete=int(ready),review=fingerprint(after),
         end=picture(world.frame()),moved=trace(actions),
         output=sha256(world.text.encode("ascii")).hexdigest(),delivery=delivery)
    return ((after,(world.x,world.y)) if ready else None),private,world.text,actions,record0


def baseline(src,j,d,load=read):
    manifest=load(src/"result.json")
    prior={}
    r=c.row(j,d)
    for k in ("intro","check"):
        title="visit%d_%d_%s"%(j,d,k)
        p=src/(title+".json")
        assert manifest["receipts"].get(title,"")== (digest(p) if p.exists() else "")
        if not p.exists():
            continue
        z,text,_=collect(p,r,load)
        prior[k]=dict(z,path=p,text=text,metrics=measure.metrics(z))
    paper=prior["intro"]["text"]
    good=int("check" in prior and prior["check"]["metrics"]["visit"] and
             prior["check"]["text"].strip()=="OK" and prior["intro"]["metrics"]["visit"])
    if "check" in prior:
        assert prior["check"]["record"]["before"]==prior["intro"]["record"]["review"]
    return paper,c.chosen(j,paper),prior,good


def seed(prior):
    x=prior.get("check")
    if not x or not x["state"]:
        return None
    start=restore_state(x["path"].with_suffix(".pt"))
    assert x["record"]["review"]==fingerprint(start[0])
    return start


def report(data,content,initial):
    return task.history([e["score"] for e in data],initial,content)


class Visitor:
    def __init__(self,h,a,i,again):
        self.old=parent.folder(h,a,i)
        self.path=folder(h,a,i)
        self.path.mkdir(exist_ok=True)
        self.again=again
        self.cfg=spec(h,a,i)
        cfg,self.actors,self.tiles=parent.construct(h,a,i)
        assert signature(cfg)==self.cfg["setup"]
        self.seal=keep(self.path/"settings.json",self.cfg)
        self.starts={(j,d):baseline(self.old,j,d) for j in (0,1) for d in (0,1)}
        self.visits=[]

    def visit(self,j,d,seq,style,mode):
        label=task.key(j,d,seq,style,mode)
        path=self.path/(label+".json")
        actor=self.actors[mode]
        opening,name,prior,initial=self.starts[j,d]
        twin=self.starts[j,1-d][0]
        content=c.screen(j,opening,twin,prior["intro"]["record"]["submitted"])["content"]
        carry=seed(prior)
        doc=opening
        if "check" in prior and prior["check"]["record"]["opened"]==0 and prior["check"]["record"]["submitted"]:
            doc=prior["check"]["text"]
        entries=[]
        snapshot=""
        keys=dict(j=j,draw=d,seq=task.ORDERS.index(seq),style=style,mode=mode)
        for k,part in enumerate(task.steps(seq)):
            if carry is None:
                break
            row=task.row(j,k,style,part)
            target=self.path/(label+"_"+str(k)+".json")
            state,cursor=carry
            start=fingerprint(state)
            after,paper,text,tape,rec=perform(actor,self.tiles,row,"read",carry,doc)
            assert rec["before"]==start==fingerprint(state)
            cursor2,verified=replay_scene(self.tiles,row,"read",cursor,doc,tape,rec,text)
            assert paper==verified
            if after is not None:
                assert cursor2==after[1] and rec["review"]==fingerprint(after[0])
                assert torch.equal(state.language[-2][0][:,:16*192],after[0].language[-2][0][:,:16*192])
            if self.again:
                assert target.exists()
            store=persist(target,text,tape,k==1,after)
            entry=dict(**store,record=rec,**keys,part="read",k=k,setup=self.seal,
                 message=checksum(row["read"]),source=checksum(doc),screen=checksum(paper),start=list(cursor))
            receipt=keep(target,entry)
            current=task.grade(k,part,j,name,opening,entry,text)
            entries.append(dict(receipt=receipt,score=current))
            if k==1 and after is not None:
                snapshot=store["state"]
                assert snapshot
                if self.again:
                    # Resume a previous process's actual record, not the current recomputation.
                    restored=restore_state(target.with_suffix(".pt"))
                    assert fingerprint(restored[0])==rec["review"] and restored[1]==after[1]
                    after=restored
            carry=after
            doc=paper
        summary=report(entries,content,initial)
        out=dict(visit=label,setup=self.seal,**keys,initial=initial,snapshot=snapshot,
               scores=summary,events=entries)
        keep(path,out)
        self.visits.append(out)
        return summary


def completed(rows):
    g=task.combine(rows)
    return dict(reports={z["visit"]:signature(z) for z in rows},totals=g,
        requirement=int(all(y["gate"] for y in g.values())),
        events=sum(len(z["events"]) for z in rows),snapshots=sum(bool(z["snapshot"]) for z in rows))


def receipt(doc,p):
    return dict(result=digest(p/"result.json"),settings=digest(p/"settings.json"),
          rows=signature(doc["reports"]),restored=doc["snapshots"],events=doc["events"])


@torch.no_grad()
def main(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    t=time.monotonic()
    again=phase=="restart"
    v=Visitor(h,a,i,again)
    order=task.EDGES[::-1] if again else task.EDGES
    for n,args in enumerate(order,1):
        path=v.path/(task.key(*args)+".json")
        if not again and path.exists():
            z=read(path)
            assert z["setup"]==v.seal
            v.visits.append(z)
        else:
            v.visit(*args)
        if n%3==0:
            print(n,round(time.monotonic()-t,1),sum(x["scores"]["four"] for x in v.visits),flush=True)
        if phase=="pilot" and n==3:
            return
    data=completed(v.visits)
    target=v.path/"result.json"
    if again:
        assert target.exists() and read(target)==data
    else:
        keep(target,data)
    if again:
        keep(v.path/"restart.json",receipt(data,v.path))
    print(a,i,phase,data["events"],data["snapshots"],data["requirement"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=c.ACTORS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("phase",choices=("pilot","all","restart"))
    main(**vars(ap.parse_args()))
