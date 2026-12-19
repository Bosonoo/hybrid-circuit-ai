"""Recount every emitted pulse including early, repeated and unrequested ones."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


FIELDS=("n","a","b","a_within","b_within","early","repeat","absent","missing",
        "distinct","ordered","joint","safe","met")
OMIT={"pair":(),"only_a":(1,),"only_b":(0,),"neither":(0,1)}


def verify(rows,labels,case):
    n=len(labels)
    assert n==len(rows) and n in (72,128)
    stats=Counter(n=n)
    first=None
    for i,(events,truth) in enumerate(zip(rows,labels,strict=True)):
        assert i==truth["i"] and len(events)==2
        valid=[]
        for j,channel in enumerate(("a","b")):
            start,due=truth["start"][j],truth["due"][j]
            ticks=events[j]
            assert ticks==sorted(set(ticks))
            stats["repeat"]+=max(0,len(ticks)-1)
            if j in OMIT[case]:
                assert start is None and due is None
                stats["absent"]+=len(ticks)
                valid.append(not ticks)
                continue
            assert start<=due
            stats[channel]+=1
            stats["early"]+=sum(v<start for v in ticks)
            stats["missing"]+=int(not ticks)
            good=len(ticks)==1 and max(start,due-20)<=ticks[0]<=due+20
            stats[channel+"_within"]+=int(good)
            valid.append(good)
        stats["joint"]+=int(all(valid))
        if case=="pair" and truth["due"][0]!=truth["due"][1]:
            stats["distinct"]+=1
            if len(events[0])==len(events[1])==1:
                a,b=truth["due"]
                stats["ordered"]+=int((a<b and events[0][0]<events[1][0]) or
                                       (a>b and events[0][0]>events[1][0]))
        if not all(valid) and first is None:
            first=dict(**truth,events=events)
    stats["safe"]=not any(stats[k] for k in ("early","repeat","absent"))
    stats["met"]=(stats["safe"] and 5*stats["joint"]>=4*n and
                  20*stats["ordered"]>=19*stats["distinct"] and
                  all(20*stats[k+"_within"]>=17*stats[k] for k in ("a","b")))
    return {k:stats[k] for k in FIELDS},first


def emit():
    detail=[]
    totals=[]
    controls=[]
    failures=[]
    for path in sorted(report.DATA.glob("v2ready[123]/ready.json")):
        run=Path(path.parent.name)
        raw=report.read(run/"ready.json")
        seed=raw["seed"]
        before=report.read(Path(raw["parent"])/"tempo.json")
        assert before["sha256"]==raw["source"] and before["proof"]==raw["proof"]
        assert raw["contacts"]==50 and raw["levels"]==2
        origin={(p["track"],p["group"],p["clock"],p["arm"]):p for p in before["panels"]}
        repeat=Path(f"v2readyagain{seed}")/"replay.json"
        if (report.DATA/repeat).exists():
            checks=report.read(repeat)
            assert checks["seed"]==seed and checks["sha256"]==raw["sha256"] and len(checks["checks"])==20
            for v in checks["checks"]:
                assert v["ticks"]==10 and v["histories"]==128 and v["delta"]==0 and v["split"]<=1.e-6
                controls.append(dict(run=run.name,seed=seed,sha256=raw["sha256"],**v))
        labels=("track","group","clock","case","arm","presence")
        index={tuple(r[k] for k in labels):r for r in raw["panels"]}
        assert len(raw["panels"])==len(index)==1400
        groups=defaultdict(list)
        for key in sorted({k[:4] for k in index}):
            trace=report.read(run/("_".join(key)+".json"))
            seen=set()
            for entry in trace["tape"]:
                arm=(entry["arm"],entry["presence"])
                assert arm not in seen
                seen.add(arm)
                meta=index[key+arm]
                assert origin[key[:3]+arm[:1]]["world"]==meta["world"]==trace["world"]
                assert trace["input"]==meta["input"]
                counts,fault=verify(entry["events"],trace["labels"],key[-1])
                assert all(counts[k]==meta[k] for k in FIELDS)
                identity=dict(run=run.name,seed=seed,**{k:meta[k] for k in labels})
                detail.append(dict(**identity,**counts))
                groups[key[:2]+key[3:]+arm].append(counts)
                if arm[1] and arm[0] in ("charge","compensated") and fault:
                    failures.append(dict(**identity,**fault))
            assert len(seen)==20
        for (track,group,case,arm,active),items in groups.items():
            aggregate={k:sum(x[k] for x in items) for k in FIELDS}
            totals.append(dict(run=run.name,seed=seed,track=track,group=group,case=case,arm=arm,
                               presence=active,panels=len(items),**aggregate))
    if detail:
        report.output("ready_summary.csv",totals)
        report.output("ready_panels.csv",detail)
        report.output("ready_replay.csv",controls)
        report.output("ready_misses.csv",failures)
        print(len(detail),"independently recounted pulse panels")


if __name__=="__main__":
    emit()
