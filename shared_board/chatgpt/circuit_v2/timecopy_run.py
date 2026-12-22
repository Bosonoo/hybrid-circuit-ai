"""TIMECOPY. A single decision and acknowledgement then independent pixel visits."""
from pathlib import Path
import sys
import torch
import time
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import timecopy_cases as task
import glanceback_run as old
import serialdesk_run as source
from glanceback_run import (build,keep,read,digest,checksum,fingerprint,persist,perform,
                           collect,replay_scene,restore_state)
from glanceback_build import files,signature

LOCK="320d1526e6ad604395eb45ba86a8860ca21a571dcb6d97505ffceb86e36944c0"
CODE=("timecopy_run","timecopy_cases","glanceback_run","glanceback_build",
      "glanceback_cell","authorsdesk_measure",*source.FILES)


def folder(h,a,i):
    return h/("v2timecopy"+a+str(i))


def config(h,a,i):
    home=old.folder(h,a,i)
    assert a in task.c.ACTORS and i in (1,2,3)
    count=len(read(home/"result.json")["receipts"])
    assert read(home/"restart.json")==dict(result=digest(home/"result.json"),replay=count,restored=1)
    assert task.lock(dict(build.practice()))==LOCK
    return dict(actor=a,seed=i,parent=digest(home/"restart.json"),settings=digest(home/"settings.json"),
             branches=sum(len(task.branches(s)) for s in task.SITES),code=files(sorted(set(CODE))),
             lock=LOCK,engine=str(torch.__version__))


def start(home,load=read):
    roots={}
    for j,d in ((0,0),(0,1),(1,0),(1,1)):
        doc,name,hist,_=source.baseline(home,j,d,load)
        z=hist["intro"]
        submitted=z["metrics"]["visit"]
        paper=doc if z["record"]["opened"]==0 and z["record"]["submitted"] else ""
        roots[j,d]=dict(document=paper,name=name if submitted else "",ok=submitted,
              path=z["path"],state=z["state"],before=z["record"]["review"])
    return roots


def check_prior(home,site,q,mode,info,row,load):
    j,d,b,k=site
    if b!=0 or q not in (5,6):
        return 0
    assert mode=="own"
    stem="visit%d_%d_%s"%(j,d,task.CHANGES[k])
    if q==5:
        stem+="_own"
    path=home/(stem+".json")
    assert digest(path)==load(home/"result.json")["receipts"][stem]
    prior,_,_=collect(path,row,load)
    assert all(info[x]==prior[x] for x in ("record","source","message","tape","body","part"))
    return 1


def collect_trials(root,home,seal,roots,load=read,full=True):
    items={}
    evidence=[]
    fingerprints={}
    for site in task.SITES:
        j,d,b,k=site
        base=roots[j,d]
        pending=base["before"] if base["state"] else ""
        doc=base["document"]
        approved=0
        stems={}
        for q,mode in task.branches(site):
            title=task.title(site,q,mode)
            path=root/(title+".json")
            if not pending:
                assert not path.exists()
                continue
            if not path.exists():
                assert not full
                if q==6:
                    break
                continue
            msg=task.message(site,q)
            z,text,moves=collect(path,msg,load)
            assert z["setup"]==seal and z["key"]==title and z["part"]==("edit" if q==6 else "read")
            r=z["record"]
            assert r["before"]==pending and r["ticks"]<=task.c.EDITOR+360
            paper=roots[j,1-d]["document"] if mode=="swap" else doc
            assert z["source"]==checksum(paper)
            grade=task.judge(site,q,mode,text,r,roots,approved)
            assert grade==z["score"]
            items[site,q,mode]=grade
            previous=check_prior(home,site,q,mode,z,msg,load)
            fingerprints[title]=digest(path)
            end=r["appeared"] if r["appeared"]>0 else len(moves)
            stem=source.trace(moves[:end])
            evidence.append(dict(j=j,draw=d,variant=b,change=k,form=j^d,role=task.FIELDS[q],mode=mode,
               **grade,earlier=previous,begin=r["before"],after=r["review"],seen=r["visible"],
               history=z["source"],answer=z["body"],prefix=stem,proof=fingerprints[title]))
            if mode=="own":
                stems[q]=(stem,r["first"],r["visible"],r["before"])
            if mode=="swap":
                assert stems[q]==(stem,r["first"],r["visible"],r["before"])
            if q==6:
                assert int(bool(z["state"]))==r["complete"]
                if r["opened"]==0 and r["submitted"]:
                    doc=text
                approved=grade["hit"]
                pending=r["review"] if z["state"] else ""
            else:
                assert not z["state"]
    out=None
    if full:
        assert items
        out=dict(setup=seal,events=signature(evidence),receipts=fingerprints,counts=task.tally(items))
    return evidence,out


def receipt(p,out):
    return dict(seal=digest(p/"result.json"),observed=len(out["receipts"]),summary=signature(out["counts"]))


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","restart")
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    home=old.folder(h,a,i)
    seal=keep(p/"settings.json",config(h,a,i))
    setup,actors,tiles=build.construct(h,a,i)
    assert setup==read(home/"settings.json")
    roots=start(home)
    again=phase=="restart"
    t=time.monotonic()
    count=0
    for site in (reversed(task.SITES) if again else task.SITES):
        j,d,b,k=site
        if phase=="pilot" and (j or d or b):
            continue
        base=roots[j,d]
        if not base["state"]:
            continue
        carry=restore_state(base["path"].with_suffix(".pt"))
        assert fingerprint(carry[0])==base["before"]
        doc=base["document"]
        ack=0
        for q,mode in task.branches(site):
            if carry is None:
                break
            key=task.title(site,q,mode)
            path=p/(key+".json")
            row=task.message(site,q)
            part="edit" if q==6 else "read"
            actor=actors["deny" if mode=="deny" else "own"]
            paper=roots[j,1-d]["document"] if mode=="swap" else doc
            if path.exists() and not again:
                stored,text,_=collect(path,row)
                if q==6:
                    carry=restore_state(path.with_suffix(".pt")) if stored["state"] else None
                    ack=stored["score"]["hit"]
                    if stored["record"]["opened"]==0 and stored["record"]["submitted"]:
                        doc=text
                continue
            if again:
                assert path.exists()
            before=fingerprint(carry[0])
            end,nextdoc,text,tape,r=perform(actor,tiles,row,part,carry,paper)
            assert before==r["before"]==fingerprint(carry[0])
            xy,check=replay_scene(tiles,row,part,carry[1],paper,tape,r,text)
            assert check==nextdoc
            if end is not None:
                assert end[1]==xy and fingerprint(end[0])==r["review"]
                assert torch.equal(carry[0].language[-2][0][:,:16*192],end[0].language[-2][0][:,:16*192])
            measured=task.judge(site,q,mode,text,r,roots,ack)
            entry=persist(path,text,tape,q==6,end)
            data=dict(**entry,record=r,source=checksum(paper),message=checksum(row[part]),
                           key=key,setup=seal,part=part,score=measured)
            check_prior(home,site,q,mode,data,row,read)
            keep(path,data)
            if q==6:
                doc=nextdoc
                carry=restore_state(path.with_suffix(".pt")) if end is not None else None
                if carry:
                    assert fingerprint(carry[0])==r["review"] and carry[1]==xy
                ack=measured["hit"]
            count+=1
            if count%20==0:
                print(a,i,phase,count,round(time.monotonic()-t,1),flush=True)
    ev,obj=collect_trials(p,home,seal,roots,full=phase!="pilot")
    if obj:
        if again:
            assert read(p/"result.json")==obj
        keep(p/"result.json",obj)
        if again:
            keep(p/"restart.json",receipt(p,obj))
        print(a,i,phase,len(ev),obj["counts"]["totals"])
    else:
        print(a,i,phase,len(ev),sum(v["earlier"] for v in ev))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
