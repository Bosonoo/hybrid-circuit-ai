"""Public aggregate and paired-change tables. Raw continuations and checkpoints stay private."""
from pathlib import Path
from collections import defaultdict
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from wick import practice,digest
from wicklive_cases import compare,total,checks,PANELS,ALL,WIRES,signature
from concordance_scores import take,validate


def path_hash(q):
    return digest(q) if q.is_file() else "pending"


def phase_info(q,tag,t):
    for start in sorted(q.glob("*/begin.json")):
        b=take(start)
        p=start.parent
        assert b["actor"]==tag["actor"] and b["seed"]==tag["seed"] and b["phase"]==p.name
        end,stop=p/"finished.json",p/"stopped.json"
        done=end.is_file()
        failed=stop.is_file()
        assert not (done and failed)
        stamp={"elapsed":-1,"pause":-1,"calls":-1,"reason":"pending"}
        if done:
            stamp=take(end)
            dest=q/("restart.json" if p.name.startswith("restart") else "result.json")
            assert digest(dest)==stamp["destination"] and digest(q/"settings.json")==stamp["settings"]
            path=p/"samples.jsonl"
            assert digest(path)==stamp["samples"]
            samples=[json.loads(line) for line in path.read_bytes().splitlines()]
            assert samples and min(x["disk"] for x in samples)>=12288
            hot=max(x["celsius"] for x in samples)
        elif failed:
            stamp=take(stop)
        t["phases"].append(dict(**tag,phase=p.name,done=int(done),failed=int(failed),
            reason=stamp.get("reason","finished"),wall=round(stamp.get("elapsed",stamp.get("seconds",-1)),3),
            wait=round(stamp.get("pause",-1),3),steps=stamp.get("calls",-1),
            highest=hot if done else -1,begin=digest(start),finish=path_hash(stop if failed else end)))


def assess(q,i,a,rates,meta,t):
    cfg=q/"settings.json"
    final=q/"restart.json"
    tag=dict(actor=a,seed=i,course="early",restart=int(final.is_file()))
    phase_info(q,tag,t)
    if not cfg.exists():
        return
    doc=take(cfg)
    h=q.parent
    p=h/f"v2scriptoriumrollgraphearly{a}{i}"
    old,books,_=validate(p,take)
    assert old["restart"] and old["actor"]==a and old["seed"]==i
    assert doc["parent"]==old["settings"] and doc["receipt"]==digest(p/"restart.json")
    assert doc["reference"]==meta and doc["arms"]==list(ALL)
    assert doc["actor"]==a and doc["seed"]==i and doc["course"]=="early"
    assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in doc["code"].items())
    t["settings"].append(dict(**tag,width=doc["count"],params=doc["weights"],gain=doc["gain"],at=doc["at"],
               check=doc["check"],limit=doc["cap"],engine=doc["engine"],model=doc["model"],
               profile=meta["profile"],parent=doc["parent"],receipt=doc["receipt"],settings=digest(cfg)))
    rows={arm:[] for arm in ALL}
    proof={}
    sources={}
    for part in PANELS:
        loc=q/(part+".json")
        if not loc.is_file():
            assert not tag["restart"]
            continue
        d=take(loc)
        path=q/(part+".private")
        assert d["panel"]==part and d["proof"]==digest(path) and d["config"]==digest(cfg)
        assert d["source"]==digest(p/(part+".json"))
        data=json.loads(path.read_bytes())
        base=take(p/(part+".json"))
        assert len(d["traces"])==2 and set(data)==set(WIRES)
        for b,v in enumerate(d["traces"]):
            assert digest(q/f"{part}{b}.state")==v["saved"]
            assert v["original"]==base["replay"][b]["snapshot"]
            assert v["sham"]==signature(base["replay"][b]["witness"])
            for arm in WIRES:
                x=v[arm]
                t["replay"].append(dict(**tag,part=part,draw=b,arm=arm,active=v["active"],initial=v["start"],
                         previous=v["original"],saved=v["saved"],sham=v["sham"],**x))
        proof[part]=signature([{k:({n:y for n,y in v.items() if n not in ("steps","final")}
                               if k in WIRES else v) for k,v in x.items()} for x in d["traces"]])
        sources[part]=digest(loc)
        for arm in ALL:
            original=books[part]
            current=original if arm=="original" else data[arm]
            items,stats=compare(part,original,current,arm,rates)
            assert d["reports"][arm]==dict(score=stats,items=signature(items),outcomes=total(items))
            rows[arm]+=items
            group=dict(**tag,part=part,arm=arm)
            t["cases"].extend(dict(**group,**x) for x in items)
            t["panels"].append(dict(**group,**stats,seconds=round(d["seconds"],2),ticks=d["ticks"],
                             both_wires=digest(loc),raw=d["proof"]))
    result=q/"result.json"
    if not result.exists():
        assert not tag["restart"]
        return
    conf=take(result)
    outcome=checks(rows)
    values={arm:total(rows[arm]) for arm in ALL}
    assert conf==dict(decision=outcome,totals=values,panels=sources,config=digest(cfg))
    if tag["restart"]:
        assert take(final)==dict(settings=digest(cfg),results=digest(result),panels=proof,decision=outcome)
    t["summary"].extend(dict(**tag,arm=k,**z) for k,z in values.items())
    t["decision"].append(dict(**tag,**outcome,result=digest(result),receipt=path_hash(final)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in ("onceballadlarge","barebriefbase","bareequalres"):
            q=report.DATA/f"v2wicklive{a}{i}"
            if q.is_dir():
                rates,_,meta=practice(report.DATA,i,take)
                assess(q,i,a,rates,meta,t)
    for name,rows in t.items():
        for j in range(0,len(rows),475):
            report.output("wicklive_"+name+"_%02d.csv"%(1+j//475),rows[j:j+475])
    print("WICKLIVE",len(t["decision"]),len(t["cases"]))


if __name__=="__main__":
    emit()
