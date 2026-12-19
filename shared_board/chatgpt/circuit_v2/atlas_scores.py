"""Score each starting world exactly once. Report every alternate ending as well."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import postmark_scores as ps
import report


def collect(path):
    d=report.read(Path(path.parent.name)/"settings.json")
    assert d["study"]=="atlas" and d["panel"] in range(13)
    panel=d["panel"]
    origin=21810197+20011*panel
    pool=22100707+10007*panel
    assert d["origin"]==origin and d["pool"]==pool
    stats,rows,match=ps.visits(path,origin,pool)
    case=report.read(path.relative_to(report.DATA))
    prefix=report.read(Path(d["previous"])/f"cut_{origin}.json")
    assert len(d["layouts"])==len(d["cases"])==8
    assert stats["stage"] in ("folio","relink","case","salute","caser","greet","lantern","halo","roundtrip")+successors.LATER
    assert stats["stage"] in ("folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER or panel==0
    assert len(rows)==32 and all(i==r["id"] for i,r in enumerate(rows))
    group=d["layouts"]
    assert Counter((p["crossed"],p["primary"]) for p in group)=={
         (False,0):2,(True,0):2,(False,1):2,(True,1):2}
    for j,scene in enumerate(group):
        assert scene["layout"]==j and scene["crossed"]==(scene["parts"][0]!=scene["parts"][1])
        assert scene["parts"][2]==(scene["parts"][0]+3)%4
        assert (scene["parts"][1]+scene["alt"])%4==0
        assert scene["alt"] not in (scene["a"],scene["b"])
        assert len(set(scene["mix"]))==4
        assert d["cases"][j]["subject"]==rows[j]["subject"]
        assert len(rows[j]["before"])==len(rows[j]["after"])==3+(panel*8+j)%5
        for k in range(4):
            row=rows[k*8+j]
            detail=case["rows"][k*8+j]
            assert detail["layout"]==j and detail["input"]==scene["responses"][k]
            assert (detail["arm"] in ("change","original"))==(k<2)
            assert row["reported"]==detail["said"] and row["task"]==detail["complete"]
            assert not row["complete"] or (not row["first"] and not row["unsafe"])
            travel=detail["travel"]
            first=prefix["replies"][j]
            row.update(panel=panel,history=panel*8+j,origin=origin,checkpoint=d["checkpoint"],sha256=d["digest"],
               crossed=scene["crossed"],selected=(k==scene["primary"]),arm=detail["arm"],request=scene["request"],
               response=detail["input"],foreign=detail["foreign"],answered=detail["decision_ok"],
               label=detail["prefix"],swatch=detail["selected"],cut=detail["cut"],
               strokes=detail["mail"]["strokes"],held=detail["held"],motion=detail["raw"],sent=detail["used"],
               earlier_failure=first["first"],defect=detail["first"],released=detail["released"],
               blocked=travel["blocked"],unverified=travel["unverified"],
               prefix_blocked=sum(first[k]["blocked"] for k in ("travel","idle")),
               prefix_unverified=sum(first[k]["unverified"] for k in ("travel","idle")))
    assert sum(r["blocked"] for r in rows)==stats["blocked"]
    assert sum(r["unverified"] for r in rows)==stats["unverified"]
    stats.update(panel=panel,origin=origin,board=prefix["board"],snapshot=prefix["sha256"],
                 screen=prefix["placement"]["background"],drift=case["delta"],
                 primary=sum(r["complete"] and r["selected"] for r in rows))
    assert not set(r["before"] for r in rows)&set(r["after"] for r in rows)
    return stats,rows,(match,group,prefix["placement"])


def totals(header,rows,ref=None):
    bundles={}
    for row in rows:
        h=bundles.setdefault(row["history"],{})
        assert row["arm"] not in h
        h[row["arm"]]=row
    assert all(set(h)=={"change","original","wait","near"} for h in bundles.values())
    n=len(bundles)
    assert n==sum(r["selected"] for r in rows)
    assert n==len(set(r["before"] for r in rows))==len(set(r["after"] for r in rows))
    assert len({r[k] for r in rows for k in ("before","after")})==2*n
    yes=[r for r in rows if r["arm"] in ("change","original")]
    primary=[r for r in yes if r["selected"]]
    controls=[r for r in rows if r["arm"] in ("wait","near")]
    one=[k["change"] for k in bundles.values()]
    cnt=lambda k,items:sum(r[k] for r in items)
    primary_ok=cnt("complete",primary)
    protected=cnt("complete",controls)
    unsafe=cnt("unsafe",rows)
    blocked=cnt("blocked",rows)+cnt("prefix_blocked",one)
    unverified=cnt("unverified",rows)+cnt("prefix_unverified",one)
    changed=sum(bool(r["changes"]) for r in rows)
    erase=cnt("name",yes)-cnt("without",yes)
    answers=cnt("name",yes)
    result=dict(**header,n=n,approved=len(yes),primary=primary_ok,protected=protected,unsafe=unsafe,
            blocks=blocked,unverified=unverified,changed=changed,initial=cnt("initial",one),update=cnt("update",one),
            starts=cnt("label",one),released=cnt("released",one),report=cnt("reported",yes),
            ink=cnt("ink",yes),fact=cnt("retained",yes),name=answers,erased=cnt("without",yes),
            erasure_delta=erase,full=cnt("complete",yes),both=sum(g["change"]["complete"] and
            g["original"]["complete"] for g in bundles.values()),all_four=sum(all(z["complete"] for z in g.values())
            for g in bundles.values()),held=cnt("held",rows))
    for k in ("change","original","wait","near"):
        result[k]=sum(g[k]["complete"] for g in bundles.values())
    losses=[]
    if ref is not None:
        lookup={(v["history"],v["arm"]):v for v in rows}
        for name in ("reported","ink","released","task"):
            losses.append(sum(r[name] and not lookup[r["history"],r["arm"]][name] for r in ref))
            result[name+"_loss"]=losses[-1]
    finished=n==104 and header["group"]=="all" and header["stage"] in ("folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER
    result["complete_set"]=finished
    if finished and ref is not None:
        result["pass_gate"]=(min(primary_ok,result["change"],result["original"])>=84
             and protected==208 and answers>=.9*208 and cnt("name",primary)>=.9*104
             and erase>=104 and not any((unsafe,blocked,unverified,changed,*losses)))
    return result


def emit():
    by={}
    panels=[]
    matched={}
    groups=[]
    failures=[]
    for f in sorted(report.DATA.glob("v2atlas*join/join_*.json")):
        panel,rows,proof=collect(f)
        i=panel["panel"]
        assert matched.setdefault(i,proof)==proof
        panels.append(panel)
        by.setdefault((panel["seed"],panel["stage"]),[]).extend(rows)
    for (seed,kind),rows in sorted(by.items()):
        shared={r["sha256"] for r in rows}
        assert len(shared)==1
        ref=by.get((seed,"roundtrip")) if kind in ("folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER and any(r["panel"]==0 for r in rows) else None
        base=dict(seed=seed,stage=kind,sha256=shared.pop())
        for tag,val in (("all",None),("coupled",False),("crossed",True)):
            section=lambda data:[r for r in data if val is None or r["crossed"]==val]
            groups.append(totals(dict(**base,group=tag),section(rows),section(ref) if ref else None))
        missing=Counter((r["arm"],r["crossed"],r["first"]) for r in rows if not r["complete"])
        failures.extend(dict(**base,arm=a,crossed=c,first=f,n=n) for (a,c,f),n in missing.items())
        report.output(f"atlas_{kind}_{seed}.csv",rows)
    for label,data in (("panels",panels),("summary",groups),("failures",failures)):
        if data:
            report.output(f"atlas_{label}.csv",data)


if __name__=="__main__":
    emit()
