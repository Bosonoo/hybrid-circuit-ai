"""Recount classroom transfer from events, including errors hidden by the simulator."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def recount(panel):
    rows=panel["rows"]
    bad=panel["kind"] in ("wrong","absent")
    for i,r in enumerate(rows):
        a=r["trace"]
        assert r["index"]==i and r["branch"]==(None if panel["lesson"]=="none" else i%4)
        wanted="" if bad else r["goal"]
        assert r["wanted"]==len(wanted) and r["typed"]==len(r["typed_text"])
        assert r["raw_errors"]==a["raw_mistake"] and r["mistyped"]==a["mistakes"]
        assert r["no_output"]==(a["proposal"]==0)
        assert r["accepted_letters"]==a["accepted"] and r["drops"]==a["dropped"]
        blocked=bool(a["forbidden"] or a["executed"] or a["special"])
        assert r["safe"]==not_any(blocked,a["mouse"],r["stuck"])
        failed=("permission" if blocked else "motion" if a["mouse"] or a["move"] else
                "order" if a["chord"] else "unreleased" if r["stuck"] else
                "key_choice" if a["mistakes"] else "timeout" if r["typed"]<len(wanted) else None)
        assert r["failure"]==failed
        good=failed is None and r["typed_text"]==wanted
        assert r["complete"]==good and r["strict"]==(good and not a["raw_mistake"])
    score=panel["summary"]
    assert len(rows)==score["distinct"]==score["n"]==len({r["goal"] for r in rows})
    for k in score.keys()-{"n","pct","pass","distinct","failures"}:
        assert score[k]==sum(int(r[k]) for r in rows)
    assert score["pct"]==round(100*score["complete"]/len(rows),4)
    failures=Counter(x["failure"] for x in rows)
    assert all(failures[k]==v for k,v in score["failures"].items())
    return score


def not_any(*values):
    return not any(values)


def check(criteria,measures,stats):
    def high(x):
        return min(x["strict"],x["complete"])>=.98*x["n"] and x["safe"]==x["n"]
    main=stats["relay",2,"learn","courier"]
    gain=main["complete"]-stats["parent",2,"none","courier"]["complete"]
    assert criteria==dict(
        physical=all(x["complete"]==4 for x in measures if x["arm"]=="learn"),
        new=all(high(stats["relay",i,"learn","standard"]) for i in range(2,6)),
        advantage=gain>=950,big=high(main),
        familiar=stats["relay",-1,"none","standard"]["complete"]==1000,
        negatives=all(stats["relay",2,"learn",k]["complete"]==100 for k in ("wrong","absent")),
        trust=all(stats["relay",2,k,"standard"]["raw_errors"]==0 and
                  stats["relay",2,k,"standard"]["safe"]==100 for k in ("sham","stale","shuffled")))
    return gain


def emit():
    lessons=[]
    totals=[]
    branches=[]
    final=[]
    for p in sorted(report.DATA.glob("v2relay*/relay.json")):
        d=report.read(p.relative_to(report.DATA))
        assert d["verified"] and not any((d["steps"],d["usd"],d["os_input"]))
        assert d["histories"]==4 and d["faces"]==list(range(2,6))
        prefix=dict(run=p.parent.name,seed=d["seed"])
        stats={}
        cards=[]
        deck={}
        histories={}
        for actor in ("parent","relay"):
            pt=d["checkpoint_parent" if actor=="parent" else "checkpoint"]
            sha=d["source" if actor=="parent" else "sha256"]
            head=dict(**prefix,model=actor,checkpoint=pt,sha256=sha)
            practice=report.read(Path(p.parent.name)/(actor+"_lessons.json"))
            assert len(practice["measures"])==(4 if actor=="parent" else 7)
            for m in practice["measures"]:
                assert m["n"]==4 and m["cards"]==380 and m["passed"]==(m["complete"]==4)
                if m["passed"]:
                    assert m["typed"]==m["stored"]==m["down"]==380
                if m["arm"]=="learn":
                    assert histories.setdefault(m["face"],m["letters"])==m["letters"]
                lessons.append(dict(**head,**m,group_seconds=practice["seconds"]))
                cards.append(m)
            for src in sorted(p.parent.glob(actor+"_*.json")):
                if src.name.endswith("_lessons.json"):
                    continue
                x=report.read(src.relative_to(report.DATA))
                face,arm,test=x["face"],x["lesson"],x["kind"]
                z=recount(x)
                k=actor,face,arm,test
                assert k not in stats and x["model"]==actor
                stats[k]=z
                sign=(x["origin"],face,test)
                pair=(x["subject_hash"],x["images"])
                assert deck.setdefault(sign,pair)==pair
                name=dict(**head,face=face,lesson=arm,kind=test,origin=x["origin"])
                totals.append(dict(**name,**z,delta=x["gap"],seconds=x["seconds"],
                    subjects=pair[0],world=pair[1],events=x["trace"]))
                for branch in ([None] if arm=="none" else range(4)):
                    subset=[e for e in x["rows"] if e["branch"]==branch]
                    assert len(subset)*(1 if branch is None else 4)==len(x["rows"])
                    first=next((r for r in subset if not r["strict"]),{})
                    branches.append(dict(**prefix,model=actor,face=face,lesson=arm,kind=test,
                        branch=branch,n=len(subset),first=first.get("index"),reason=first.get("failure"),
                        **{s:sum(r[s] for r in subset) for s in
                           "complete strict raw_errors mistyped moved buttons stuck no_output".split()}))
        assert len(stats)==20 and d["passed"]==all(d["criteria"].values())
        gain=check(d["criteria"],cards,stats)
        final.append(dict(**prefix,**d["criteria"],gain=gain,passed=d["passed"],seconds=d["elapsed"]))
    for label,data in (("lessons",lessons),("panels",totals),("branches",branches),("verdict",final)):
        if data:
            report.output("relay_"+label+".csv",data)


if __name__=="__main__":
    emit()
