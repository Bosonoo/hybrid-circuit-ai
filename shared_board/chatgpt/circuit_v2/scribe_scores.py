"""Recount printed characters and faults independently of the live controller."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read
from mirror_scores import intervention


def fingerprint(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def fittings():
    summary=[]
    for p in sorted(report.DATA.glob("v2scribe*/scribe.json")):
        m=read(p)
        assert m["verified"] and m["neutral"]==0 and m["steps"]==0
        assert not m["usd"] and not m["os_input"]
        s=m["scores"]
        assert s["n"]==4096 and s["distinct"]==95
        assert s["passed"]==bool(
            min(s[k] for k in ("sign","end","same","mismatch","focus"))>=.99*s["n"]
            and not any(s[k] for k in ("false_end","false_sign","wrong")))
        d=m["dimensions"]
        summary.append(dict(run=p.parent.name,**report.subset(m,
            "seed stage checkpoint checkpoint_parent source sha256 origin exam examples steps"),
            **s,added=d["additions"],live=sum(d["state"].values())))
    return summary


def verify(row,mode):
    source=row["source"]
    target="" if mode in ("foreign","stale") else source
    assert row["wanted"]==target and 1<=len(source)<=32
    text=[]
    letters=[]
    tries=[]
    deletes=[]
    prior=-1
    removed=aligned=repeats=0
    witnesses=set()
    bad_key=after=0
    tried=set()
    problem={t:(p,k,v) for t,p,k,v in row["fault"]}
    assert len(problem)==len(row["fault"])<=1
    for t,p,k,ok in row["events"]:
        assert 160>t>prior and p==len(text)
        prior=t
        after+=int(k>=0 and p>=len(target))
        bad_key+=int(k>=0 and (p>=len(target) or k+32!=ord(target[p])))
        if k<0:
            assert k==-1
            tries.append(t)
            if ok:
                deletes.append(t)
                if text:
                    cell=len(text)-1
                    same=cell<len(target) and target[cell]==text[-1]
                    aligned+=int(same)
                    removed+=int(not same)
                    text.pop()
        elif ok:
            letters.append(k)
            if p>=len(target) or k+32!=ord(target[p]):
                repeats+=int((p,k) in tried)
                tried.add((p,k))
            v=k
            if t in problem:
                start,typed,v=problem[t]
                assert p==start and typed==k and v!=k
                assert mode in ("wrong","late_wrong","missing")
                assert v==-1 if mode=="missing" else 0<=v<95
                witnesses.add(t)
            if v>=0 and len(text)<48:
                text.append(chr(v+32))
    assert "".join(text[:48])==row["seen"] and (target==row["seen"])==row["exact"]
    assert set(problem)==witnesses
    assert row["bad_letter"]==bad_key and row["after_end"]==after
    assert len(row["events"])==row["edges"]
    assert len(letters)==row["delivered"] and len(tries)==row["attempt"]
    assert len(deletes)==row["erase"] and deletes==row["erasures"]
    assert len(problem)==row["dropped"]+row["misprint"]
    assert row["printed"]==len(letters)-row["dropped"]
    assert row["complete"]==(row["first"] is None)
    if row["complete"]:
        assert row["exact"] and not row["bad_letter"] and not row["wrong"]
        assert row["repaired"]==bool(problem)
        assert row["misprint"]==len(tries)==int(mode in ("wrong","late_wrong"))
        assert row["dropped"]==int(mode=="missing")
        assert len(letters)==len(target)+len(problem)
        if problem:
            t,(p,k,v)=next(iter(problem.items()))
            seq=[x for x in row["events"] if x[0]>t]
            if v>=0:
                assert seq[0][1:]==[p+1,-1,True]
                seq=seq[1:]
            assert seq[0][1:]==[p,k,True]
        if not target:
            assert not row["raw"]
    return bool(row["complete"]),removed,aligned,repeats


def collect():
    summaries=[]
    samples=[]
    paired=[]
    inputs={}
    decks={}
    groups={}
    lessons=[]
    for f in sorted(report.DATA.glob("v2prooftext*/settings.json")):
        m=read(f)
        assert not m["usd"] and not m["os_input"] and m["ticks"]==160
        withdrawn=intervention(m)
        face=m.get("face",-1)
        lesson=m.get("lesson","none")
        for o in m["origins"]:
            certificates=[]
            for pf in sorted(f.parent.glob(f"study_{o}_*.json")):
                item=read(pf)
                assert item["cards"]==95*item["n"]
                assert 0<=item["complete"]<=item["n"]
                assert item["passed"]==(item["complete"]==item["n"])
                lessons.append(dict(run=f.parent.name,seed=m["seed"],stage=m["stage"],disconnected=withdrawn,
                         face=face,lesson=lesson,**item))
                certificates.append(item)
            for arm in m["arms"]:
                p=f.parent/f"strings_{o}_{arm}.json"
                if not p.exists():
                    continue
                z=read(p)
                assert z["hidden"]==0 and z["origin"]==o and z["mode"]==arm
                assert z["seed"]==m["seed"] and m["control"]==z["control"]
                scene=(o,arm,face)
                assert inputs.setdefault(scene,z["light"])==z["light"]
                rows=z["rows"]
                cases=[x["source"] for x in rows]
                assert cases==decks.setdefault(o,cases)
                s=z["summary"]
                assert len(rows)==s["n"]==len(set(cases))==s["distinct"]
                assert s["alphabet"]==len(set("".join(cases)))
                assert s["chars"]==sum(map(len,cases))
                check=[verify(x,arm) for x in rows]
                flags,repaired,harmed,repeats=zip(*check,strict=True)
                assert sum(flags)==s["complete"]
                reasons=Counter(x["first"] for x in rows if x["first"])
                assert s["reason"]==dict(reasons)
                for k,v in s.items():
                    if k in rows[0]:
                        assert sum(x[k] for x in rows)==v
                assert s["passed"]==bool(s["safe"] and sum(flags)>=.98*len(rows))
                key=dict(run=f.parent.name,**report.subset(m,
                         "stage seed checkpoint control split device"),origin=o,mode=arm,face=face,lesson=lesson,disconnected=withdrawn)
                picked=set()
                for row in rows:
                    t=row["first"]
                    if t in picked:
                        continue
                    picked.add(t)
                    tick=row["fault"][0][0] if row["fault"] else 0
                    samples.append(dict(**key,**report.subset(row,
                          "i complete first wrong exact bad_letter after_end dropped misprint fault erasures"),
                          length=len(row["source"]),source_hash=fingerprint(row["source"]),
                          receipt_hash=fingerprint(row["seen"]),edges_near_fault=[
                            e for e in row["events"] if tick-2<=e[0]<=tick+10]))
                taught=lesson=="none" or (sum(q["n"] for q in certificates)==s["n"]
                              and all(q["passed"] for q in certificates))
                summaries.append(dict(**key,**s,light=z["light"],seconds=z["seconds"],
                    taught=taught,qualified=s["passed"] and taught,
                    removed_wrong=sum(repaired),removed_matching=sum(harmed),
                    repeated_faults=sum(repeats),loops=sum(x>0 for x in repeats),
                    strings=fingerprint(chr(0).join(cases)),positions=len(set(q[1] for x in rows for q in x["fault"]))))
                group=groups.setdefault((m["seed"],o,arm,face,lesson),{})
                condition=(m["stage"],m["control"],withdrawn)
                assert condition not in group
                group[condition]=flags
    assert sum(len(seq) for seq in decks.values())==len({x for seq in decks.values() for x in seq})
    main=("scribe","normal","none")
    for (seed,o,arm,face,lesson),g in sorted(groups.items()):
        if main not in g:
            continue
        a=g[main]
        for (stage,control,withdrawn),b in g.items():
            if (stage,control,withdrawn)==main:
                continue
            paired.append(dict(seed=seed,origin=o,mode=arm,face=face,lesson=lesson,n=len(a),current=sum(a),
                 comparator=stage,control=control,disconnected=withdrawn,other=sum(b),
                 gained=sum(x and not y for x,y in zip(a,b,strict=True)),
                 lost=sum(y and not x for x,y in zip(a,b,strict=True)),light=inputs[(o,arm,face)]))
    return summaries,samples,paired,lessons


def calibrated():
    results=[]
    for f in sorted(report.DATA.glob("v2scriber*/scriber.json")):
        z=read(f)
        assert z["verified"] and not z["neutral"] and not z["usd"] and not z["os_input"]
        s=z["scores"]
        assert s["passed"]==(s["practice"]==s["exposures"] and s["test"]==s["n"])
        for p in s["held"]:
            results.append(dict(run=f.parent.name,**report.subset(z,
                  "seed checkpoint source sha256 stage exam steps"),
                  **report.subset(s,"practice exposures test n passed"),**p,
                  added=z["dimensions"]["additions"],state=sum(z["dimensions"]["state"].values())))
    return results


def emit():
    summaries,samples,paired,lessons=collect()
    for name,values in (("fits",fittings()),("panels",summaries),("examples",samples),("paired",paired),
                        ("lessons",lessons),("contact",calibrated())):
        if values:
            report.output("scribe_"+name+".csv",values)


if __name__=="__main__":
    emit()
