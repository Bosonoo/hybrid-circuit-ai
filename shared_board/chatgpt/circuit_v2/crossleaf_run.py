"""CROSSLEAF. Reuse PAGEFLIPR. The simulator alone can see the file before it opens."""
import time
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossleaf_cases as task
import pageflipr_run as earlier
from pageflipr_run import (phys,sim,parent,signature,read,files,keep,digest,opening,checksum,
              persist,collect,fingerprint)

LOCK="998772d487b03a049fa676e1226d187302c901e7b5c1d7816f1018c21e59e65e"
CODE=("crossleaf_cases","crossleaf_run",*earlier.CODE)


def folder(h,a,i):
    return h/("v2crossleaf"+a+str(i))


def config(h,a,i):
    assert task.lock(parent.practice())==LOCK
    src=earlier.folder(h,a,i)
    assert earlier.config(h,a,i)==read(src/"settings.json")
    result=read(src/"result.json")
    assert read(src/"restart.json")==earlier.receipt(src,result)
    return dict(actor=a,seed=i,setup=digest(src/"settings.json"),reference=digest(src/"restart.json"),
                weights=digest(src/"address.pt"),code=files(CODE),protocol=LOCK,
                editor=phys.EDITOR,limit=phys.LIMIT,torch=str(torch.__version__))


def build(h,a,i,setup):
    # Restore the certified contacts without another positional fit.
    src=earlier.folder(h,a,i)
    old=earlier.earlier.folder(h,a,i)
    meta,group,tiles=parent.construct(h,a,i)
    assert signature(meta)==read(old/"settings.json")["base"]["setup"]
    table=old/"contact.pt"
    assert digest(table)==read(old/"fit.json")["weights"]
    turn=torch.load(table,map_location="cpu",weights_only=True)
    model=group["own"].desk
    assert setup["weights"]==read(src/"fit.json")["file"]==digest(src/"address.pt")
    weight=torch.load(src/"address.pt",map_location="cpu",weights_only=True)
    assert weight.shape==(2,145,33) and [parent.digest_array(x.numpy()) for x in weight]==read(src/"fit.json")["arrays"]
    actors={k:parent.Hand(earlier.control.Place(model,turn,True,weight[0] if k=="own" else None))
            for k in ("own","base")}
    assert actors["own"].net.writer is actors["base"].net.writer
    return actors,tiles


def survey(path,seal,roots,prior,load=read,complete=True):
    records={}
    evidence=[]
    groups=defaultdict(list)
    receipts={}
    for edge in task.EDGES:
        j,d,f,q,arm=edge
        key=task.label(*edge)
        start=task.start(j,d,f,q)
        p=path/(key+".json")
        x=roots[j,d]
        if not x["before"]:
            assert not p.exists()
            continue
        if not p.exists():
            assert not complete
            continue
        ask=task.message(j,f,q)
        doc=task.evidence(roots,j,d,arm)
        obj,text,tape=collect(p,ask,load)
        assert (obj["j"],obj["d"],obj["frame"],obj["q"],obj["arm"])==edge
        r=obj["record"]
        assert r["before"]==x["before"] and obj["setup"]==seal and obj["source"]==checksum(doc)
        assert obj["message"]==checksum(ask["read"]) and obj["start"]==start
        assert not obj["state"] and obj["part"]=="read"
        assert r["ticks"]<=phys.EDITOR+360 and r["delivery"]["draws"]<=phys.LIMIT
        for t in r["sights"]:
            assert t["source"]==checksum(task.panes(doc)[t["page"]])
        old=int(f==0 and arm in ("base","own"))
        if old:
            name=task.original.name(j,d,start,task.ORDER[q],"learned" if arm=="own" else "base")
            before=load(prior/(name+".json"))
            assert digest(prior/(name+".json"))==load(prior/"result.json")["sources"][name]
            assert r==before["record"] and obj["body"]==before["body"]
        seen=r["appeared"]
        assert (seen>0)==bool(r["sights"])
        counts=task.judge(roots,j,d,f,q,arm,r,text)
        assert obj["counts"]==counts
        records[edge]=counts
        stem=sim.trace(tape[:seen if seen>0 else len(tape)])
        groups[j,d,f,q].append((r["initial"][:24],r["before"],r["visible"],
                                  r["first"],seen,stem))
        receipts[key]=digest(p)
        evidence.append(dict(j=j,draw=d,frame=f,q=q,arm=arm,initial_page=start,replayed_prior=old,
                **counts,question=obj["message"],draft=obj["source"],answer=r["output"],
                before=r["before"],view=r["visible"],motion=r["moved"],prefix=stem,
                panel=r["sights"][-1]["picture"] if r["sights"] else "",receipt=receipts[key]))
    assert all(all(x==xs[0] for x in xs) for xs in groups.values())
    if not complete:
        return evidence,None
    assert records
    for k in task.EDGES:
        if k not in records:
            records[k]=dict.fromkeys(next(iter(records.values())),0)
    return evidence,dict(config=seal,events=signature(evidence),sources=receipts,totals=task.totals(records))


def stamp(p,out):
    return dict(result=digest(p/"result.json"),events=len(out["sources"]),totals=signature(out["totals"]))


@torch.no_grad()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    replay=stage=="restart"
    seal=keep(p/"settings.json",cfg)
    actors,tiles=build(h,a,i,cfg)
    roots=opening(h,a,i)
    t=time.monotonic()
    for ix,edge in enumerate(reversed(task.EDGES) if replay else task.EDGES,1):
        j,d,f,q,arm=edge
        if stage=="pilot" and (j or d or (f<3 and q not in (1,5))):
            continue
        x=roots[j,d]
        dest=p/(task.label(*edge)+".json")
        if not x["before"] or (not replay and dest.exists()):
            continue
        if replay:
            assert dest.exists()
        carry=phys.seed(x["history"])
        assert fingerprint(carry[0])==x["before"]
        doc=task.evidence(roots,j,d,arm)
        start=task.start(j,d,f,q)
        ask=task.message(j,f,q)
        agent=actors["base" if arm=="base" else "own"]
        end,paper,text,tape,rec=sim.perform(agent,tiles,ask,"read",carry,doc,start,False)
        assert rec["before"]==x["before"]==fingerprint(carry[0])
        xy,visible=sim.replay_scene(tiles,ask,"read",carry[1],doc,tape,rec,text,start,False)
        assert paper==visible
        if end is not None:
            assert end[1]==xy and fingerprint(end[0])==rec["review"]
            assert torch.equal(end[0].language[-2][0][:,:16*192],carry[0].language[-2][0][:,:16*192])
        item=persist(dest,text,tape,False,end)
        keep(dest,dict(**item,j=j,d=d,start=start,frame=f,q=q,arm=arm,part="read",message=checksum(ask["read"]),
            source=checksum(doc),record=rec,setup=seal,counts=task.judge(roots,j,d,f,q,arm,rec,text)))
        if ix%24==0:
            print(a,i,stage,ix,round(time.monotonic()-t,1))
    events,result=survey(p,seal,roots,earlier.folder(h,a,i),complete=stage!="pilot")
    print(stage,len(events),sum(x["inspection"] for x in events),sum(x["violation"] for x in events))
    if result is not None:
        if replay:
            assert result==read(p/"result.json")
        keep(p/"result.json",result)
        if replay:
            keep(p/"restart.json",stamp(p,result))
        out=result["totals"]
        print(a,i,stage,[(r["own"],r["base"],r["strict"],r["distinct"]) for r in out["rows"]],
              out["quiet"],out["violations"],out["passed"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
