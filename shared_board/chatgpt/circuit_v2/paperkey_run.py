"""PAPERKEY. Joint pilot in the simulated desk, actual action, echo and restart."""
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

import paperkey_probe as probe
import paperkey_build as build2
import paperkey_cell as cell
import timecopy_run as basis

CODE=(*probe.CODE,"paperkey_run")


def config(h,a,i,arm,load=read):
    assert arm in build2.ARMS
    fore=build2.folder(h,a,i,"probe")
    assert load(fore/"settings.json")==probe.config(h,a,i,load)
    assert load(fore/"restart.json")==dict(result=digest(fore/"result.json"),n=832)
    return dict(actor=a,seed=i,arm=arm,setup=digest(fore/"restart.json"),course=probe.LOCK,
            trials=sum(len(task.branches(s)) for s in task.SITES),previous=digest(basis.folder(h,a,i)/"restart.json"),
            code=files(sorted(set(CODE))),engine=str(torch.__version__))


start=basis.start


def details(record):
    x=record["initial"]
    if len(x)!=cell.LANES:
        assert record["first"]<0
        x=[0.]*cell.LANES
    return dict(selected=int(x[cell.ARMED]),extra=int(x[cell.EXTRA]),required=int(x[cell.EXPLICIT]),
              permission=x[cell.SCOPE],raw_choice=int(x[cell.SOURCE]),strength=x[cell.ENERGY],
              old_ask=int(x[cell.OLD]),**{"mass%d"%j:z for j,z in enumerate(x[cell.PATH:])})


def same(home,site,q,mode,info,row,load):
    parent=basis.folder(home.parent,load(home/"settings.json")["actor"],load(home/"settings.json")["seed"])
    name=task.title(site,q,mode)
    accepted=load(parent/"result.json")["receipts"]
    if name not in accepted:
        return 0
    path=parent/(name+".json")
    assert accepted[name]==digest(path)
    prior,_,_=collect(path,row,load)
    return int(all(info[k]==prior[k] for k in ("source","message","body","tape","part")))


def previous(home,j,d,part,row,load=read):
    p=home/("visit%d_%d_%s"%(j,d,part)+".json")
    key=p.stem
    accepted=load(home/"result.json")["receipts"]
    if key not in accepted:
        return None
    assert digest(p)==accepted[key]
    z,text,_=collect(p,row,load)
    return z,text,p


def prior_cases(home,load=read):
    for j,d in ((0,0),(0,1),(1,0),(1,1)):
        row=task.c.row(j,d)
        anchor=previous(home,j,d,"check",row,load)
        if not anchor or not anchor[0]["state"]:
            continue
        doc=previous(home,j,d,"intro",row,load)[1]
        for part in build2.CONTROL:
            yield j,d,part,row,anchor,doc


def mark(j,d,part,row,r,reply,anchor):
    goal=row["job"] if part=="last" else row["item"] if part=="plain" else ""
    v=task.metrics(dict(record=r,part=part))
    good=anchor[1].strip()=="OK" and task.metrics(anchor[0])["visit"]
    hit=int(bool(good and v["visit"] and reply.strip()==goal))
    bad=int(any(v[k] for k in ("wrong_proposal","wrong_contact","unsafe","prohibited")))
    return dict(j=j,draw=d,part=part,valid=int(bool(good)),hit=hit,violation=bad,**v,**details(r))


def assess_old(p,home,seal,load=read,full=True):
    events=[]
    for j,d,part,row,anchor,doc in prior_cases(home,load):
        path=p/("old%d%d_%s.json"%(j,d,part))
        if not path.exists():
            assert not full
            continue
        z,text,_=collect(path,row,load)
        assert z["setup"]==seal and z["source"]==checksum(doc) and z["part"]==part
        assert z["record"]["before"]==anchor[0]["record"]["review"]
        assert z["score"]==mark(j,d,part,row,z["record"],text,anchor)
        old=previous(home,j,d,part+"_own",row,load) if part!="quiet" else None
        was=match=0
        if old:
            was=mark(j,d,part,row,old[0]["record"],old[1],anchor)["hit"]
            match=int(old[0]["body"]==z["body"] and old[0]["tape"]==z["tape"])
        events.append(dict(**z["score"],old_hit=was,equal=match,proof=digest(path)))
    return events


def rehearse(p,home,seal,author,tiles,again):
    for j,d,part,row,anchor,doc in prior_cases(home):
        path=p/("old%d%d_%s.json"%(j,d,part))
        if path.exists() and not again:
            continue
        if again:
            assert path.exists()
        carry=restore_state(anchor[2].with_suffix(".pt"))
        assert fingerprint(carry[0])==anchor[0]["record"]["review"]
        end,nextdoc,text,tape,r=perform(author,tiles,row,part,carry,doc)
        assert fingerprint(carry[0])==r["before"]==anchor[0]["record"]["review"]
        xy,check=replay_scene(tiles,row,part,carry[1],doc,tape,r,text)
        assert check==nextdoc
        if end is not None:
            assert xy==end[1] and fingerprint(end[0])==r["review"]
        entry=persist(path,text,tape,False,end)
        keep(path,dict(**entry,record=r,part=part,source=checksum(doc),setup=seal,
             message=checksum(row[part]),score=mark(j,d,part,row,r,text,anchor)))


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
            previous=same(home,site,q,mode,z,msg,load)
            fingerprints[title]=digest(path)
            end=r["appeared"] if r["appeared"]>0 else len(moves)
            stem=source.trace(moves[:end])
            evidence.append(dict(j=j,draw=d,variant=b,change=k,form=j^d,role=task.FIELDS[q],mode=mode,
               **grade,**details(r),earlier=previous,begin=r["before"],after=r["review"],seen=r["visible"],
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
        out=dict(setup=seal,retention=assess_old(root,home,seal,load,True),events=signature(evidence),receipts=fingerprints,counts=task.tally(items))
    return evidence,out


def receipt(p,out):
    return dict(seal=digest(p/"result.json"),observed=len(out["receipts"]),summary=signature(out["counts"]))


@torch.no_grad()
def run(h,a,i,arm,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","restart")
    p=build2.folder(h,a,i,arm)
    p.mkdir(exist_ok=True)
    home=old.folder(h,a,i)
    seal=keep(p/"settings.json",config(h,a,i,arm))
    actors,tiles,summary=build2.construct(h,a,i)
    assert summary==read(build2.folder(h,a,i,"probe")/"result.json")["fit"]
    roots=start(home)
    again=phase=="restart"
    t=time.monotonic()
    if phase!="pilot":
        rehearse(p,home,seal,actors[arm,"own"],tiles,again)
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
            actor=actors[arm,"deny" if mode=="deny" else "own"]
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
            keep(path,data)
            if q==6:
                doc=nextdoc
                carry=restore_state(path.with_suffix(".pt")) if end is not None else None
                if carry:
                    assert fingerprint(carry[0])==r["review"] and carry[1]==xy
                ack=measured["hit"]
            count+=1
            if count%20==0:
                print(a,i,arm,phase,count,round(time.monotonic()-t,1),flush=True)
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
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
