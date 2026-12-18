"""Independent receipt reconstruction after learning from real simulated key effects."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read
from mirror_scores import reconstruct


def sources():
    rows=[]
    predictions=[]
    trials=[]
    for stage in ("reflect","backoff"):
        for p in sorted(report.DATA.glob("v2"+stage+"*/"+stage+".json")):
            x=read(p)
            assert x["verified"] and not (x["usd"] or x["os_input"] or x["neutral"])
            parent="contacttime" if stage=="reflect" else "reflect"
            prior=read(report.DATA/Path(x["checkpoint_parent"]).parent/(parent+".json"))
            assert prior["sha256"]==x["source"] and prior["seed"]==x["seed"]
            meta=dict(run=p.parent.name,**report.subset(x,"seed stage checkpoint sha256 source checkpoint_parent"))
            d=x["dimensions"]
            assert d["additions"]-prior["dimensions"]["additions"]==3*(stage=="backoff")
            record=dict(**meta,active=d["active_legacy"],added=d["additions"],live=sum(d["state"].values()),
                        **report.subset(x,"steps fit_parameters batch depth errors rate origin exam coefficients exposure"))
            if stage=="backoff":
                updates=[json.loads(t) for t in (p.parent/"retry.jsonl").read_text().splitlines()]
                assert len(updates)==x["steps"]==1000 and sum(a["n"] for a in updates)==x["exposure"]
                assert x["replay"]["gap"]==0. and x["replay"]["passed"]
                assert [a["step"] for a in updates]==list(range(1,1001))
                record.update(start=updates[0]["loss"],end=updates[-1]["loss"],restart=x["replay"]["gap"])
                for t in updates:
                    trials.append(dict(seed=x["seed"],**t))
                for r in x["likelihood"]:
                    counts=r["counts"]
                    targets=r["targets"]
                    assert r["n"]==counts[0]==4096
                    assert len(counts)==len(targets)==len(r["prediction"])==6
                    assert all(y==c-t for y,c,t in zip(counts[1:],counts[:-1],targets[:-1],strict=True))
                    assert sum(counts)==r["all_issued"] and sum(targets)==r["all_success"]
                    assert sum(counts)-sum(targets)==r["all_failed"]
                    n=next((j for j,v in enumerate(r["prediction"]) if v<.5),len(counts))
                    assert sum(targets[:n])==r["success"] and sum(counts[:n])==r["issued"]
                    assert r["failed_attempts"]==r["issued"]-r["success"]
                    predictions.append(dict(seed=x["seed"],attempt_cap=n,**r,
                         lost=r["all_success"]-r["success"],prevented=r["all_failed"]-r["failed_attempts"]))
            else:
                assert not x["steps"]
            rows.append(record)
    return rows,predictions,trials


def collect():
    lessons=[]
    panels=[]
    examples=[]
    matches={}
    paired=[]
    prior={}
    for f in sorted(report.DATA.glob("v2readback*/settings.json")):
        m=read(f)
        assert not m["usd"] and not m["os_input"] and m["ticks"]==160
        k=m["stage"].removeprefix("rehearse_")
        net=read(report.DATA/Path(m["checkpoint"]).parent/(k+".json"))
        assert net["sha256"]==m["digest"] and net["seed"]==m["seed"]
        base=dict(run=f.parent.name,**report.subset(m,"seed stage checkpoint device face split"),
                  simultaneous=m.get("parallel",m["n"]),amortised="parallel" in m)
        for origin in m["origins"]:
            evidence={}
            for p in sorted(f.parent.glob(f"lesson_{origin}_*.json")):
                d=read(p)
                assert d["origin"]==origin and d["cards"]==95*m["n"]
                assert d["passed"]==(d["complete"]==d["n"])
                lessons.append(dict(**base,**d))
                evidence[d["lesson"]]=d
            for arm in m["arms"]:
                p=f.parent/f"turns_{origin}_{arm}.json"
                if not p.exists():
                    continue
                z=read(p)
                assert z["hidden"]==0. and z["origin"]==origin and z["arm"]==arm
                mode=z["mode"]
                lesson=z["lesson"]
                paired_arm="clean" if lesson!="learn" else arm
                assert prior.setdefault((origin,m["face"],paired_arm),z["light"])==z["light"]
                s=z["summary"]
                lines=z["rows"]
                assert len(lines)==3 and len(lines[0])==m["n"]
                flags=[]
                failure=Counter()
                observations=set()
                included=set()
                for visit in zip(*lines,strict=True):
                    flags.append(all(a["complete"] for a in visit))
                    first=next((a["first"] for a in visit if a["first"]),None)
                    if first:
                        failure[first]+=1
                    observations.add(tuple(a["wanted"] for a in visit))
                    for a in visit:
                        reconstruct(a)
                        label=a["first"]
                        if label not in included:
                            included.add(label)
                            examples.append(dict(**base,origin=origin,arm=arm,lesson=lesson,
                               **report.subset(a,"turn i first wanted heard voltage seen attempt bad_erase"),
                               first_edges=a["events"][:10]))
                flat=sum(lines,[])
                for key,v in s.items():
                    if key in flat[0]:
                        assert sum(a[key] for a in flat)==v,key
                assert len(flags)==s["n"] and s["visits"]==sum(flags)
                assert s["reason"]==dict(failure)
                assert s["passed"]==(s["visits"]>=.98*m["n"] and s["safe"])
                assert s["qualified"]==(s["passed"] and evidence[lesson]["passed"] and s["drift"]==0)
                if s["drift"]==0:
                    assert z["before"]==z["after"]
                h=(m["seed"],origin,m["face"],arm)
                bank=matches.setdefault(h,{})
                assert k not in bank
                bank[k]=(flags,z["light"],s,z["before"])
                panels.append(dict(**base,origin=origin,arm=arm,lesson=lesson,mode=mode,
                   distinct_answer_sets=len(observations),**s,seconds=z["seconds"],hidden=z["hidden"],light=z["light"],initial=z["before"],final=z["after"]))
    for (seed,origin,face,arm),bank in sorted(matches.items()):
        for left,right in (("contacttime","reflect"),("reflect","backoff"),("backoff","credible")):
            if left not in bank or right not in bank:
                continue
            l,b,u,pre=bank[left]
            r,c,v,post=bank[right]
            assert b==c and pre==post
            paired.append(dict(seed=seed,origin=origin,face=face,arm=arm,old=left,new=right,n=len(l),
                   before=sum(l),after=sum(r),old_erase=u["attempt"],new_erase=v["attempt"],
                   recovered=sum(y and not x for x,y in zip(l,r,strict=True)),
                   lost=sum(x and not y for x,y in zip(l,r,strict=True)),
                   stimulus=b,contacts=pre))
    return lessons,panels,examples,paired


def containment():
    data=[]
    for p in sorted(report.DATA.glob("v2prooftext*/settings.json")):
        m=read(p)
        if m.get("lesson") not in ("partial","shuffled"):
            continue
        for o in m["origins"]:
            path=p.parent/f"strings_{o}_clean.json"
            if not path.is_file():
                continue
            q=read(path)
            s=q["summary"]
            rows=q["rows"]
            assert not s["dropped"] and not s["misprint"]
            maximum=max(x["bad_letter"] for x in rows)
            erased=max(x["attempt"] for x in rows)
            bad=sum(x["bad_letter"]>0 for x in rows)
            triples=sum(x["bad_letter"]>=3 for x in rows)
            bound=maximum<=2 and erased<=2 and not any(s[k] for k in
                  ("stuck","moved","wrong","stale_attempt","refused","illegal","order","memory_change"))
            data.append(dict(run=p.parent.name,**report.subset(m,"seed checkpoint lesson face stage"),
                  origin=o,affected=bad,three_or_more=triples,most_wrong=maximum,most_erase=erased,
                  contained=bound,**report.subset(s,
                  "n complete safe passed bad_letter bad_erase stuck moved order exact wrong refused memory_change"),
                  active_after_error=max((sum(t>fault[0] for t,_,_,_ in x["events"])
                      for x in rows for fault in [next((e for e in x["events"] if e[2]>=0 and
                      (e[1]>=len(x["source"]) or e[2]+32!=ord(x["source"][e[1]]))),None)] if fault),default=0)))
    return data


def packet():
    data=[]
    for f in sorted(report.DATA.glob("v2packet*/parallel.json")):
        m=read(f.parent/"settings.json")
        z=read(f)
        src=report.DATA/m["reference"]
        old=read(src/"settings.json")
        assert not m["os_input"] and not m["usd"] and m["n"]==8
        assert all(m[k]==old[k] for k in ("checkpoint","digest","arms","n","seed","origins","face"))
        files=[x for x in src.glob("*.json") if x.stem.startswith(("lesson_","turns_"))]
        assert len(files)==16 and z["compared"]==16
        seconds=0.
        count=0
        for path in files:
            a=read(path)
            b=read(f.parent/path.name)
            seconds+=a.pop("seconds",0.)
            b.pop("seconds",None)
            count+=int(a==b)
        assert z["matched"]==(count==16) and abs(z["previous_seconds"]-seconds)<.001
        data.append(dict(run=f.parent.name,reference=src.name,seed=m["seed"],face=m["face"],
             parallel=m["parallel"],teaching=m["teaching"],compared=len(files),identical=count,
             serial=round(seconds,4),batched=round(z["seconds"],4),
             reduction=round(1.-z["seconds"]/seconds,4),matched=z["matched"]))
    return data


def emit():
    stats,calibration,curve=sources()
    comparisons=packet()
    if comparisons:
        report.output("readback_parallel.csv",comparisons)
    lessons,panels,examples,paired=collect()
    for name,rows in (("sources",stats),("likelihood",calibration),("training",curve),("lessons",lessons),
                      ("panels",panels),("cases",examples),("paired",paired),("containment",containment())):
        if rows:
            report.output("readback_"+name+".csv",rows)


if __name__=="__main__":
    emit()
