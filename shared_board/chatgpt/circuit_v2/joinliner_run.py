"""JOINLINER. One first-key decision, all earlier histories plus untouched caret controls."""
from pathlib import Path
import sys
import time
import torch
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinliner_cases as task
import joinline_run as baseline
import joinline_world as sim
import joinliner_cell as optics
import crossleaf_run as source
from crossleaf_run import (phys,parent,signature,read,files,keep,digest,opening,checksum,
                            persist,collect,fingerprint,stamp)

LOCK="c0227a7f2b936cd52e1cbdd0f9ccc2ea50a4f9fe1499a0f7eade6ed964a5659e"
CODE=("joinliner_cases","joinliner_cell","joinliner_run","joinline_cases","joinline_cell","joinline_run","joinline_world","sequel_cases",
      "doorway_cell","ribbon_world","ribbon_cell","keyway_world","keyway_cell",*source.CODE)
PARENT={"tail":"own","stale":"own","begin":"tail","silence":"begin"}


def folder(h,a,i):
    return h/("v2joinliner"+a+str(i))


def config(h,a,i):
    assert task.lock(dict(parent.practice()))==LOCK
    base=source.config(h,a,i)
    prev=baseline.folder(h,a,i)
    assert baseline.config(h,a,i)==read(prev/"settings.json")
    assert read(prev/"restart.json")==stamp(prev,read(prev/"result.json"))
    return dict(reference_run=digest(prev/"restart.json"),actor=a,seed=i,reference=base["reference"],setup=signature(base),
        weights=base["weights"],code=files(CODE),protocol=LOCK,
        editor=sim.EDITOR,limit=sim.LIMIT,torch=str(torch.__version__))


def construct(h,a,i,cfg):
    earlier,tiles=baseline.construct(h,a,i,cfg)
    x=earlier["own"].desk
    actors={"replace":earlier["replace"],"base":earlier["own"]}
    for mode in ("own","forced","deny","shuffle","consume"):
        y=optics.Boundary(x,contact(i,mode),mode=="consume")
        y.mode=mode if mode in ("forced","deny") else "own"
        y.deny=mode=="deny"
        actors[mode]=parent.Hand(y)
    assert all(b.net.writer is x.net.writer for b in actors.values())
    return actors,tiles


def edge_key(j,d,mark,arm):
    return f"border{j}{d}_{mark}_{arm}"


def contact(seed,arm):
    return optics.fit(task.lessons(),seed,arm=="shuffle")


def boundary_counts(q,base,other,rec,text,doc,shown):
    row=task.judge(q,"own",base,other,rec,text,doc,shown)
    # An empty challenge has no original prefix. Require an actual committed
    # Write and matching length even here.
    proof=rec["evidence"]
    delivered=int(bool(row["accepted"] and rec["opened"]==0 and rec["submitted"] and
             proof["old"]==len(doc) and proof["edits"]==len(text) and proof["kept"] and text.strip()))
    return dict(delivered=delivered,gap=delivered*task.separate(doc,text),
                needless=int(bool(text and text[0].isspace() and (not doc or doc[-1].isspace()))),
                violation=row["violation"],look=row["look"],length=len(doc),inserted=len(text),
                ticks=row["ticks"],presses=row["presses"],applied=row["applied"],
                dropped=row["dropped"],retries=row["retries"] if "retries" in row else rec["delivery"]["retries"])


def edges(path,seal,roots,load,complete):
    rows=[]
    before={}
    for j,d,mark in task.ENDINGS:
        b=roots[j,d]
        peer=roots[j,1-d]
        doc=task.challenge(b["document"],mark)
        ask=task.ask((j,d,0,0),"own")
        for a in task.CONTROLS:
            p=path/(edge_key(j,d,mark,a)+".json")
            if not p.exists():
                assert not complete or not b["before"]
                continue
            item,text,tape=collect(p,ask,load)
            r=item["record"]
            e=r["evidence"]
            assert item["setup"]==seal and item["site"]==[j,d,mark] and item["mode"]==a
            assert item["part"]=="read" and item["message"]==checksum(ask["read"])
            assert item["source"]==checksum(b["document"]) and e["initial"]==checksum(doc)==item["document"]
            assert r["before"]==b["before"] and not item["state"]
            last=r["menu"]
            prefix=(r["before"],r["visible"],last,sim.trace(tape[:last]))
            assert prefix==before.setdefault((j,d),prefix)
            assert all(x["source"]==checksum(task.original.pg.panes(b["document"])[x["page"]]) for x in r["sights"])
            assert (e["loaded"]>=0)==(r["opened"]==0)
            old=doc if r["opened"]==0 else ""
            assert e["prefix"]==checksum(old) and e["edits"]==len(text)
            assert e["displayed"]==checksum(old+text)
            assert e["actual"]==checksum(doc+text if r["opened"]==0 and r["submitted"] else doc)
            assert item["counts"]==boundary_counts(0,b,peer,r,text,doc,b["document"])
            rows.append(dict(j=j,draw=d,mark=mark,arm=a,**item["counts"],before=prefix[0],prefix=prefix[-1],
                old=e["initial"],after=e["actual"],answer=item["body"],moved=r["moved"],receipt=digest(p)))
    return rows


def challenge_run(path,seal,actors,tiles,roots,stage):
    for j,d,mark in reversed(task.ENDINGS) if stage=="restart" else task.ENDINGS:
        if stage=="pilot" and (j or d):
            continue
        b=roots[j,d]
        if not b["before"]:
            continue
        doc=task.challenge(b["document"],mark)
        ask=task.ask((j,d,0,0),"own")
        shown=b["document"]
        for a in task.CONTROLS:
            dest=path/(edge_key(j,d,mark,a)+".json")
            if stage=="restart":
                assert dest.is_file()
            elif dest.exists():
                continue
            carry=phys.seed(b["history"])
            assert b["before"]==fingerprint(carry[0])
            end,updated,text,tape,rec=sim.perform(actors[a],tiles,ask,"read",carry,doc,shown,True,0)
            xy,recovered=sim.replay_scene(tiles,ask,"read",carry[1],doc,shown,True,tape,rec,text,0)
            assert recovered==updated
            if end is not None:
                assert xy==end[1] and fingerprint(end[0])==rec["review"]
            obj=persist(dest,text,tape,False,end)
            nums=boundary_counts(0,b,roots[j,1-d],rec,text,doc,shown)
            keep(dest,dict(**obj,site=[j,d,mark],mode=a,source=checksum(shown),part="read",
                   document=checksum(doc),message=checksum(ask["read"]),record=rec,counts=nums,setup=seal))


def decision(rows,ends):
    keys=("gap","delivered","violation","needless","intact","together","unchanged","fixed","lost",
        "changed_draws","introduced","added","name","fresh","space","original","more_keys")
    reports=[]
    for a in ("base","shuffle","consume","own"):
        v=[r for r in rows if r["arm"]==a]
        u=[r for r in ends if r["arm"]==a]
        reports.append(dict(arm=a,n=len(v),**{k:sum(t[k] for t in v) for k in keys},
                       challenge=len(u),appropriate=sum(t["gap"] for t in u),
                       false=sum(t["needless"] for t in u),unsafe=sum(t["violation"] for t in u)))
    old,sham,consume,new=reports
    passed=int(new["delivered"]>=22 and new["gap"]>=max(22,old["gap"]+16,sham["gap"]+8)
               and new["intact"]==new["together"] and new["lost"]==0
               and new["appropriate"]>=15 and not new["false"] and not new["violation"] and not new["unsafe"])
    return dict(rows=reports,mechanical=passed)


def contrast(path,site,roots,load,complete):
    j,d,start,q=site
    if q==3 or not roots[j,d]["before"]:
        return []
    cfg=load(path/"settings.json")
    earlier=baseline.folder(path.parent,cfg["actor"],cfg["seed"])
    name=task.key(site,"own")
    ask=task.ask(site,"own")
    reference,first,initial=collect(earlier/(name+".json"),ask,load)
    base=roots[j,d]
    peer=roots[j,1-d]
    doc=base["document"]
    old=reference["record"]
    assert old["before"]==base["before"]
    prior=boundary_counts(q,base,peer,old,first,doc,doc)
    rows=[]
    for mode in ("base","shuffle","consume","own"):
        now=(earlier if mode=="base" else path)/(task.key(site,"own" if mode=="base" else mode)+".json")
        if not now.exists():
            assert not complete
            continue
        item,body,tape=collect(now,ask,load)
        r=item["record"]
        n=old["menu"]
        assert r["before"]==old["before"] and r["visible"]==old["visible"] and n==r["menu"]
        assert sim.trace(tape[:n])==sim.trace(initial[:n])
        v=boundary_counts(q,base,peer,r,body,doc,doc)
        eq=int(first.strip()==body.strip())
        both=prior["delivered"]*v["delivered"]
        good=item["counts"]
        rows.append(dict(j=j,draw=d,start=start,q=q,arm=mode,**v,intact=both*eq,together=both,
                unchanged=int(first==body),fixed=(1-prior["gap"])*v["gap"],lost=prior["delivered"]*(1-v["delivered"]),
                changed_draws=int(r["delivery"]["draws"]!=old["delivery"]["draws"]),
                introduced=prior["gap"]*(1-v["gap"]),added=int(body==" "+first),
                name=good["name"],fresh=good["fresh"],space=good["space"],original=good["original"],
                more_keys=r["applied"]-old["applied"],first_difference=task.difference(first.strip(),body.strip()),
                body=item["body"],before=reference["body"],receipt=digest(now)))
    return rows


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
    assert obj["counts"]==task.judge(q,"own" if mode in task.EXTRA else mode,base,other,r,text,doc,exposed)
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
    contrasts=[]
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
        contrasts.extend(contrast(path,site,roots,load,complete))
    ends=edges(path,seal,roots,load,complete)
    if not complete:
        return events,None,ends,contrasts
    for row in ends:
        receipts[edge_key(row["j"],row["draw"],row["mark"],row["arm"])]=row["receipt"]
    narrow=decision(contrasts,ends)
    original=task.aggregate(totals)
    safe=not any(row["violation"] for row in ends+events)
    credit=int(safe and narrow["mechanical"])
    return events,dict(config=seal,events=signature(events),sources=receipts,
            totals=dict(**original,trials=totals,contrasts=signature(contrasts),edges=signature(ends),
                      mechanical=credit,detailed=narrow["rows"],both=credit*original["passed"])),ends,contrasts


@torch.no_grad()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    cfg=config(h,a,i)
    path=folder(h,a,i)
    path.mkdir(exist_ok=True)
    replay=stage=="restart"
    seal=keep(path/"settings.json",cfg)
    for arm in ("own","shuffle"):
        w=contact(i,arm)
        hit=lambda rows:sum(int(optics.vote(w,l,r)==bool(y)) for l,r,y in rows)
        keep(path/(arm+"_weights.json"),dict(setup=seal,train=hit(task.lessons()),
             challenge=hit(task.lessons(True)),weights=w.tolist()))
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
                numerics=task.judge(q,"own" if mode in task.EXTRA else mode,base,other,rec,text,doc,shown)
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
    challenge_run(path,seal,actors,tiles,roots,stage)
    events,res,ends,changes=survey(path,seal,roots,complete=stage!="pilot")
    print("mechanical",[(x["arm"],x["n"],x["gap"],x["appropriate"]) for x in decision(changes,ends)["rows"]])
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
