"""PAPERKEYR. Joint pilot in the simulated desk, actual action, echo and restart."""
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
import paperkeyr_build as build2
from paperkey_build import folder as prior_folder
from paperkey_run import (start,details,assess_old,rehearse,collect_trials,receipt)
import paperkey_cell as cell
import timecopy_run as basis

def config(h,a,i,arm,load=read):
    assert arm in build2.ARMS
    tag="select" if arm=="first" else arm
    prev=build2.original.config(h,a,i,tag,load)
    transfer,fit=build2.source(h,a,i,load)
    return dict(prev,arm=arm,code=files(sorted(set(build2.CODE))),near=transfer,trained=fit,
           display="first" if arm=="first" else "joint",added=0 if arm=="first" else 32)


@torch.no_grad()
def run(h,a,i,arm,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","restart")
    p=build2.folder(h,a,i,arm)
    p.mkdir(exist_ok=True)
    home=old.folder(h,a,i)
    seal=keep(p/"settings.json",config(h,a,i,arm))
    actors,tiles,summary=build2.construct(h,a,i,arm)
    assert summary==read(prior_folder(h,a,i,"probe")/"result.json")["fit"]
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
        print(a,i,arm,phase,len(ev),obj["counts"]["totals"])
    else:
        print(a,i,phase,len(ev),sum(v["earlier"] for v in ev))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
