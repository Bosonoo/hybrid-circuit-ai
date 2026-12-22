"""JOINLINE. Reopen at the visible caret, type with the mouse and keep the same state."""
from pathlib import Path
import sys
import time
import torch
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinline_cases as task
import joinline_world as sim
import joinline_cell as optics
import crossleaf_run as source
from crossleaf_run import (phys,parent,signature,read,files,keep,digest,opening,checksum,
                            persist,collect,fingerprint,stamp)

LOCK="97393fc115bcec3102c9172af327712dfb6f0292eb7e922b0d8a84db74f27922"
CODE=("joinline_cases","joinline_cell","joinline_run","joinline_world","sequel_cases",
      "doorway_cell","ribbon_world","ribbon_cell","keyway_world","keyway_cell",*source.CODE)
PARENT={"tail":"own","stale":"own","begin":"tail","silence":"begin"}


def folder(h,a,i):
    return h/("v2joinline"+a+str(i))


def config(h,a,i):
    assert task.lock(dict(parent.practice()))==LOCK
    base=source.config(h,a,i)
    return dict(actor=a,seed=i,reference=base["reference"],setup=signature(base),
        weights=base["weights"],code=files(CODE),protocol=LOCK,
        editor=sim.EDITOR,limit=sim.LIMIT,torch=str(torch.__version__))


def construct(h,a,i,cfg):
    earlier,tiles=source.build(h,a,i,cfg)
    x=earlier["own"].desk
    actors={"replace":earlier["own"]}
    for mode in ("own","forced","deny"):
        y=optics.Occupied(x,x.signal,x.active_turn,x.position.contact)
        y.mode=mode
        y.deny=mode=="deny"
        actors[mode]=parent.Hand(y)
    assert all(b.net.writer is x.net.writer for b in actors.values())
    return actors,tiles


def inspect(path,site,mode,seal,base,other,doc,prior,load):
    j,d,start,q=site
    key=task.key(site,mode)
    probe=task.ask(site,mode)
    p=path/(key+".json")
    obj,text,tape=collect(p,probe,load)
    assert obj["setup"]==seal and obj["site"]==list(site) and obj["mode"]==mode
    assert obj["part"]=="read" and obj["message"]==checksum(probe["read"])
    r=obj["record"]
    e=r["evidence"]
    assert r["before"]==prior and obj["document"]==e["initial"]==checksum(doc)
    exposed=task.offered(mode,doc,base["document"],other["document"])
    assert checksum(exposed)==obj["source"]
    assert bool(obj["state"])==(mode=="own" and q!=3 and bool(r["complete"]))
    assert len(r["sights"])==r["page_calls"]<=2
    for event in r["sights"]:
        assert event["source"]==checksum(task.pg.panes(exposed)[event["page"]])
    # Reconstruct only for audit. The actor always runs against the editor's actual committed buffer.
    loaded=r["opened"]==0 and mode!="replace"
    assert (e["loaded"]>=0)==loaded
    prefix=doc if loaded else ""
    assert checksum(prefix)==e["prefix"] and e["old"]==len(prefix)
    assert checksum(prefix+text)==e["displayed"] and e["present"]==len(prefix)+len(text)
    assert e["edits"]==len(text) and e["kept"]==int((prefix+text).startswith(doc))
    assert e["edits"]==r["typed"]-r["dropped"]-r["delivery"].get("pending",0)
    after=prefix+text if r["opened"]==0 and r["submitted"] else doc
    assert checksum(after)==e["actual"]
    assert obj["counts"]==task.judge(q,mode,base,other,r,text,doc,exposed)
    end=r["appeared"] if r["appeared"]>0 else r["menu"]
    header=(r["visible"],r["before"],r["first"],r["initial"],end,sim.trace(tape[:end]))
    row=dict(j=j,draw=d,page=start,q=q,arm=mode,**obj["counts"],question=obj["message"],
       document=obj["document"],exposed=obj["source"],after=e["actual"],answer=obj["body"],
       before=r["before"],review=r["review"],prefix=header[-1],motion=r["moved"],checkpoint=obj["state"],
       receipt=digest(p))
    return obj,row,after,header


def survey(path,seal,roots,load=read,complete=True):
    events=[]
    totals=[]
    receipts={}
    for site in task.SITES:
        j,d,start,q=site
        base=roots[j,d]
        other=roots[j,1-d]
        group={}
        result={}
        matched=defaultdict(list)
        for mode in task.sequence(q):
            name=task.key(site,mode)
            pred=PARENT.get(mode)
            ready=bool(base["before"]) if not pred else pred in group and group[pred]["record"]["complete"]
            exists=(path/(name+".json")).is_file()
            if not ready or not exists:
                assert not exists and (not ready or not complete)
                continue
            prev=group[pred]["record"]["review"] if pred else base["before"]
            doc=result[pred] if pred else base["document"]
            obj,row,end,header=inspect(path,site,mode,seal,base,other,doc,prev,load)
            if mode in ("own","blank","swap","replace","tail","stale"):
                matched[pred].append(header)
            group[mode]=obj
            result[mode]=end
            receipts[name]=row["receipt"]
            events.append(row)
        assert all(all(x==g[0] for x in g) for g in matched.values())
        totals.append(task.compare(site,group))
    if not complete:
        return events,None
    return events,dict(config=seal,events=signature(events),sources=receipts,
                  totals=dict(**task.aggregate(totals),trials=totals))


@torch.no_grad()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    cfg=config(h,a,i)
    path=folder(h,a,i)
    path.mkdir(exist_ok=True)
    replay=stage=="restart"
    seal=keep(path/"settings.json",cfg)
    actors,tiles=construct(h,a,i,cfg)
    roots=opening(h,a,i)
    clock=time.monotonic()
    for site in reversed(task.SITES) if replay else task.SITES:
        j,d,start,q=site
        if stage=="pilot" and (j or d or start):
            continue
        base=roots[j,d]
        other=roots[j,1-d]
        if not base["before"]:
            continue
        branches={}
        for mode in task.sequence(q):
            dest=path/(task.key(site,mode)+".json")
            if replay:
                assert dest.exists() or mode in PARENT
            parent_mode=PARENT.get(mode)
            if parent_mode:
                carry,doc=branches[parent_mode]
                if carry is None:
                    assert not dest.exists()
                    branches[mode]=(None,doc)
                    continue
            else:
                carry,doc=phys.seed(base["history"]),base["document"]
                assert fingerprint(carry[0])==base["before"]
            assert not replay or dest.exists()
            shown=task.offered(mode,doc,base["document"],other["document"])
            agent=actors.get(mode,actors["own"])
            row=task.ask(site,mode)
            append=mode!="replace"
            before=fingerprint(carry[0])
            if not replay and dest.exists():
                obj,text,tape=collect(dest,row)
                rec=obj["record"]
                if not parent_mode and mode!="own":
                    continue
                if mode not in ("own",) or (rec["complete"] and not obj["state"]):
                    # Recover non-snapshotted transitions from the actual parent.
                    end,updated,out,_,same=sim.perform(agent,tiles,row,"read",carry,doc,shown,append,start)
                    assert out==text and same==rec
                else:
                    end=phys.restore_state(dest.with_suffix(".pt")) if obj["state"] else None
                xy,updated=sim.replay_scene(tiles,row,"read",carry[1],doc,shown,append,
                                           tape,rec,text,start)
            else:
                end,updated,text,tape,rec=sim.perform(agent,tiles,row,"read",carry,doc,shown,append,start)
                xy,recovered=sim.replay_scene(tiles,row,"read",carry[1],doc,shown,append,
                                                tape,rec,text,start)
                assert updated==recovered
                saved=persist(dest,text,tape,mode=="own" and q!=3,end)
                numerics=task.judge(q,mode,base,other,rec,text,doc,shown)
                keep(dest,dict(**saved,site=list(site),part="read",mode=mode,source=checksum(shown),
                     document=checksum(doc),message=checksum(row["read"]),record=rec,counts=numerics,setup=seal))
            assert rec["before"]==before==fingerprint(carry[0])
            assert rec["evidence"]["actual"]==checksum(updated)
            if end is not None:
                assert xy==end[1] and fingerprint(end[0])==rec["review"]
                if mode=="own" and q!=3 and not replay:
                    end=phys.restore_state(dest.with_suffix(".pt"))
                    assert fingerprint(end[0])==rec["review"] and end[1]==xy
            branches[mode]=(end,updated)
        if q==3:
            print(a,i,stage,j,d,start,round(time.monotonic()-clock,1))
    events,res=survey(path,seal,roots,complete=stage!="pilot")
    print(stage,len(events),sum(r["joined"] for r in events),sum(r["violation"] for r in events))
    if res is not None:
        if replay:
            assert read(path/"result.json")==res
        keep(path/"result.json",res)
        if replay:
            keep(path/"restart.json",stamp(path,res))
        report=res["totals"]
        print([(r["kept"],r["joined"],r["name"],r["whole"],r["transferred"]) for r in report["rows"]],
                report["passed"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
