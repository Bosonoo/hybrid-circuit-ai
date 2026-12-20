"""Physical delivery after selective word-ending writes. Hashes, no text."""
from collections import defaultdict
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tailpress_run import (place,prior,where,settings,digest,signature,subjects,folder,
       FAMILIES,COURSES,identity,ALL)
from tailpiece_match import key,stats,config,SOURCES
from quarto_desk_scores import read_visit,grant,array,exists

DATA=report.DATA


def sources(i,t):
    out={}
    root=Path("v2tailpiecematch"+str(i))
    if not all(exists(root/(k+".json")) for k in SOURCES):
        return out
    proofs={c+"_"+f:digest(where(DATA,f,i,c)/"result.json") for c in COURSES for f in FAMILIES}
    for k in SOURCES:
        r=report.read(root/(k+".json"))
        assert r["setup"]==config(DATA,i,proofs,k)
        out[k]=r["rows"]
    return out


def accounting(old,direct,sent):
    changed=lost=wrong=press=0
    for k,v in sent.items():
        a=old[k]
        if a["attempted"] and v["attempted"]:
            changed+=int(k not in ("draft","wait","gave","quiet") and a["choice"]!=v["choice"])
        if k!="draft":
            lost+=int(bool(a["complete"] and not v["complete"]))
        wrong+=int(bool(v.get("typed_wrong") and not a.get("typed_wrong")))
        press+=int(bool(v.get("bad_press") and not a.get("bad_press")))
    z=sent["draft"]
    good=int(bool(z["delivered"] and z["success"] and z["entered"] and not z["typed_wrong"]
                and z["clean"] and not z["pressing"] and not z["bad_press"]))
    transfer=int(not old["draft"]["delivered"] or good)
    return dict(correct_delivery=good,kept=transfer,followups_lost=lost,new_wrong=wrong,
                new_bad=press,destination_changes=changed,direct_early=direct["early"])


def verify(t,m,d,pack,old,src,cfg,scans):
    c,f,i=m["course"],m["family"],m["seed"]
    j=d["i"]
    pair=read_visit(t,m,pack,d)
    if pair is None:
        return None
    summary,doc=pair
    ref=src/("select"+str(j)+".json")
    raw=report.read(ref)
    assert raw["settings"]==cfg["authorized"] and doc["source"]==digest(DATA/ref)
    linked=prior(raw,j,(DATA/ref.with_suffix(".private")).read_bytes())
    before=report.read(old/("case"+str(j)+".json"))
    assert before["setup"]==signature(report.read(old/"settings.json"))
    for x in doc["rows"]:
        assert x["control"]==linked.get(x["stage"],("",{}))[1]
    lookup=lambda g:{r["stage"]:r for r in g["rows"]}
    notice=accounting(lookup(before),doc["direct"],lookup(doc))
    added=int(doc["direct"]["early"] and not before["direct"]["early"])
    delivered=notice["correct_delivery"]*summary["verified"]
    physical=doc["physical"]
    gain=int(added and delivered and physical["early"])
    evidence={}
    # Never attribute a source score to a truncated, failed or altered delivery.
    if scans and delivered:
        code=key(f,c,j,"select")
        assert doc["direct"]==physical
        evidence=stats(physical["words"],{k:v[code] for k,v in scans.items()},c)
    t["stories"].append(dict(**m,i=j,source=digest(DATA/ref),receipt=summary["receipt"],
            previous=digest(DATA/old/("case"+str(j)+".json")),verified=summary["verified"],
            new_early=added,transferred=gain,**notice,**physical,**evidence))
    return dict(**summary,**notice,new_early=added,transferred=gain,
        words=physical["words"],adequate=physical["adequate"],
        paired=int(physical["early"] and physical["late"] and not physical["foil"]),
        union_covered=evidence.get("union_covered",0),studied_covered=evidence.get("studied_covered",0),
        measured=int(bool(evidence)),qualified=summary["whole"]*evidence.get("union_pass",0))


def decide(t,m,records,menus,scanned):
    q=grant(records,menus)
    extra={k:sum(r[k] for r in records) for k in ("kept","correct_delivery","followups_lost",
             "new_wrong","new_bad","destination_changes","new_early","transferred","measured")}
    clean=not (extra["followups_lost"] or extra["new_wrong"] or extra["new_bad"])
    preserved=bool(clean and extra["kept"]==4 and extra["transferred"]==extra["new_early"])
    # Do not mix unmatched physical drafts into the coverage denominator.
    q["scored_words"]=sum(r["words"] for r in records if r["measured"])
    if not scanned:
        for k in ("matched","studied","qualified","passed"):
            q[k]=""
    t["decisions"].append(dict(**m,**q,**extra,preserved=int(preserved),
                  narrow=int(bool(preserved and extra["new_early"])),source_ready=int(scanned)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        scans=sources(i,t)
        for f in FAMILIES:
            for c in COURSES:
                m=dict(seed=i,family=f,course=c)
                dest=place(Path(),f,i,c)
                p=dest/"settings.json"
                if not exists(p):
                    continue
                old=folder(Path(),f,i,c,"live")
                src=where(Path(),f,i,c)
                cfg=report.read(p)
                assert cfg==settings(report.read(old/"settings.json"),report.read(src/"settings.json"))
                done=exists(dest/"result.json")
                t["settings"].append(dict(**m,parent=cfg["authorized"],file=signature(cfg),**cfg["transfer"],
                                           done=int(done)))
                if not exists(dest/"openings.json"):
                    continue
                current=report.read(dest/"openings.json")
                previous=report.read(old/"openings.json")
                assert current["setup"]==signature(cfg) and current["rows"]==previous["rows"]
                assert current["file"]==previous["file"]==digest(DATA/dest/"openings.npy")
                assert np.array_equal(array(dest/"openings.npy"),array(old/"openings.npy"))
                keys={(r["i"],r["stage"],r["view"]):r for r in current["rows"]}
                assert len(keys)==32
                witnessed=exists(dest/"replay.json")
                if witnessed:
                    a=report.read(dest/"replay.json")
                    assert all(a["proof"][k]==v for k,v in identity(DATA/dest).items())
                    assert a["rows"]==report.read(old/"replay.json")["rows"]
                t["menu"].append(dict(**m,checked=32,success=sum(r["success"] for r in current["rows"]),
                      replayed=int(witnessed),actions=current["file"]))
                pack=dest,cfg,keys,witnessed
                records=[]
                for d in subjects():
                    v=verify(t,m,d,pack,old,src,cfg,scans)
                    if v is not None:
                        records.append(v)
                if done:
                    result=report.read(dest/"result.json")
                    assert result["settings"]==signature(cfg) and len(records)==4
                    assert result["replays"]==[digest(DATA/dest/("replay"+str(j)+".json")) for j in range(4)]
                    assert all(q["verified"] for q in records)
                    decide(t,m,records,list(keys.values()),bool(scans))
    print("TAILPRESS",len(t["stories"]),len(t["decisions"]))
    for k,rows in t.items():
        if rows:
            report.output("tailpress_"+k+".csv",rows)


if __name__=="__main__":
    emit()
