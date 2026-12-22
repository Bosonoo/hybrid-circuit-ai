"""PASTPAGE. Screen and hand trials. Only the submitted opening and plant are restored."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pastpage_open as opening
from pastpage_open import (old,task,build2,fingerprint,perform,checksum,persist,collect,read,
                          keep,digest,restore_state,files,signature,replay_scene)
import paperkey_review as legacy
import paperkey_run as baseline
legacy.activate()

CODE=sorted(set((*opening.CODE,"pastpage_run","paperkey_review")))
CHECK=("last","plain")


def folder(h,a,i,case):
    assert case in opening.CONDITIONS
    return h/("v2pastpage"+case+a+str(i))


def config(h,a,i,case,load=read):
    assert case in opening.CONDITIONS
    p=opening.folder(h,a,i)
    parent=load(p/"settings.json")
    assert parent==dict(opening.config(h,a,i,load),torch=parent["torch"])
    assert load(p/"restart.json")==dict(drafts=4,result=digest(p/"result.json"))
    return dict(actor=a,seed=i,condition=case,base=digest(p/"restart.json"),files=files(CODE),
           desk=parent["course"],trials=sum(len(task.branches(s)) for s in task.SITES),
           old=list(CHECK),torch=str(torch.__version__))


def sources(h,a,i,load=read):
    p=opening.folder(h,a,i)
    roots,events=opening.inventory(p,old.folder(h,a,i),load)
    assert load(p/"result.json")==opening.result(p,events)
    return roots


def plain_copy(roots,proof):
    roots={site:dict(v) for site,v in roots.items()}
    assert len(proof)==4
    for j,d in opening.ORDER:
        roots[j,d]["before"]=proof["%d%d"%(j,d)]
    return roots


def get_state(root,case,width):
    prior=restore_state(root["path"].with_suffix(".pt"))
    assert fingerprint(prior[0])==root["before"]
    out=opening.fork(prior,case,width)
    assert fingerprint(prior[0])==root["before"]
    return out


def assignments(roots,case,width):
    hashes={}
    for (j,d),r in roots.items():
        key="%d%d"%(j,d)
        hashes[key]=fingerprint(get_state(r,case,width)[0]) if r["state"] else ""
    return hashes


def check_name(site,part):
    return "owner"+"".join(map(str,site))+"_"+part


def earlier(p,setup,roots,load=read,full=True):
    seen=[]
    for site in task.SITES:
        j,d,b,k=site
        row=task.message(site,6)
        anchor=p/(task.title(site,6,"own")+".json")
        if not anchor.is_file():
            continue
        origin=collect(anchor,row,load)
        if not origin[0]["state"]:
            continue
        for part in CHECK:
            path=p/(check_name(site,part)+".json")
            if not path.is_file():
                assert not full
                continue
            z,text,_=collect(path,row,load)
            assert z["setup"]==setup and z["key"]==path.stem and z["part"]==part
            assert z["record"]["before"]==origin[0]["record"]["review"]
            expected=origin[1] if origin[0]["record"]["opened"]==0 and origin[0]["record"]["submitted"] else roots[j,d]["document"]
            assert z["source"]==checksum(expected)
            grade=baseline.mark(j,d,part,row,z["record"],text,origin)
            assert z["score"]==grade
            seen.append(dict(variant=b,change=k,proof=digest(path),**grade))
    return seen


def old_comparison(p,home,seal,roots,load=read,full=True):
    receipts=load(p/"roots.json")
    assert receipts["setup"]==seal
    real=plain_copy(roots,receipts["origins"])
    events,obj=baseline.collect_trials(p,home,seal,real,load,full)
    extra=earlier(p,seal,real,load,full)
    if obj is not None:
        obj.update(roots=digest(p/"roots.json"),other=extra)
    return events,extra,obj


def act(actor,tiles,row,carry,part,paper):
    before=fingerprint(carry[0])
    end,doc,text,tape,r=perform(actor,tiles,row,part,carry,paper)
    assert before==r["before"]==fingerprint(carry[0])
    xy,check=replay_scene(tiles,row,part,carry[1],paper,tape,r,text)
    assert doc==check
    if end is not None:
        assert end[1]==xy and fingerprint(end[0])==r["review"]
        assert torch.equal(carry[0].language[-2][0][:,:16*192],end[0].language[-2][0][:,:16*192])
    return end,doc,text,tape,r


def write(p,setup,key,row,part,paper,result,grade):
    end,_,text,tape,r=result
    path=p/(key+".json")
    entry=persist(path,text,tape,part=="edit",end)
    data=dict(**entry,record=r,source=checksum(paper),message=checksum(row[part]),
                    key=key,setup=setup,part=part,score=grade)
    keep(path,data)


def trial(p,actors,tiles,site,roots,case,seal,hashes,again):
    j,d,b,k=site
    base=roots[j,d]
    if not base["state"]:
        return 0
    carry=get_state(base,case,actors["own"].desk.slow.width)
    assert fingerprint(carry[0])==hashes["%d%d"%(j,d)]
    doc=base["document"]
    ack=count=0
    for q,mode in task.branches(site):
        if carry is None:
            break
        key=task.title(site,q,mode)
        path=p/(key+".json")
        row=task.message(site,q)
        part="edit" if q==6 else "read"
        actor=actors["deny" if mode=="deny" else "own"]
        paper=roots[j,1-d]["document"] if mode=="swap" else doc
        if again:
            assert path.is_file()
        if again or not path.is_file():
            new=act(actor,tiles,row,carry,part,paper)
            grade=task.judge(site,q,mode,new[2],new[4],roots,ack)
            write(p,seal,key,row,part,paper,new,grade)
        count+=1
        if q==6:
            owner=collect(path,row)
            saved,text,_=owner
            carry=restore_state(path.with_suffix(".pt")) if saved["state"] else None
            if carry is not None:
                assert fingerprint(carry[0])==saved["record"]["review"]
            ack=saved["score"]["hit"]
            if saved["record"]["opened"]==0 and saved["record"]["submitted"]:
                doc=text
    if carry is not None:
        for part in CHECK:
            key=check_name(site,part)
            path=p/(key+".json")
            row=task.message(site,6)
            if again:
                assert path.exists()
            if again or not path.exists():
                new=act(actors["own"],tiles,row,carry,part,doc)
                grade=baseline.mark(j,d,part,row,new[4],new[2],owner)
                write(p,seal,key,row,part,doc,new,grade)
    return count


def receipt(p,obj):
    return dict(source=digest(p/"result.json"),counts=signature(obj["counts"]),
            trial=len(obj["receipts"]),prior=len(obj["retention"]),owner=len(obj["other"]))


@torch.no_grad()
def run(h,a,i,case,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","restart")
    p=folder(h,a,i,case)
    p.mkdir(exist_ok=True)
    home=old.folder(h,a,i)
    seal=keep(p/"settings.json",config(h,a,i,case))
    actors,tiles=opening.actors(h,a,i)
    roots=sources(h,a,i)
    hashes=assignments(roots,case,actors["own"].desk.slow.width)
    keep(p/"roots.json",dict(setup=seal,origins=hashes))
    again=phase=="restart"
    start=time.perf_counter()
    if phase!="pilot":
        baseline.rehearse(p,home,seal,actors["own"],tiles,again)
    count=0
    for n,site in enumerate(reversed(task.SITES) if again else task.SITES,1):
        if phase=="pilot" and any(site[:3]):
            continue
        count+=trial(p,actors,tiles,site,roots,case,seal,hashes,again)
        if n%2==0:
            print(a,i,case,phase,count,round(time.perf_counter()-start,1),flush=True)
    events,other,obj=old_comparison(p,home,seal,roots,full=phase!="pilot")
    assert count==len(events) or phase=="pilot"
    if obj is not None:
        if again:
            assert read(p/"result.json")==obj
        keep(p/"result.json",obj)
        if again:
            keep(p/"restart.json",receipt(p,obj))
        print(case,phase,obj["counts"]["totals"],sum(x["hit"] for x in other))
    else:
        print(case,phase,len(events),len(other))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
