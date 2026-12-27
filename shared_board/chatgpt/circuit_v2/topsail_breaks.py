"""TOPSAIL. Post-hoc, separate failures to choose a destination from selecting an object."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import topsail_cases as t
from loom_counts import rows,buckets


def analysis(data):
    items=buckets(data,"seed","arm","method")
    out=[]
    for (i,a,m),history in items.items():
        assert len(history)==672
        for idx in range(len(t.TASKS)):
            for key in t.BRANCH:
                sample=[v for v in history if v["pair"]//8==idx and v["branch"]==key]
                assert len(sample)==16
                actions=Counter(v["action"]for v in sample)
                intended=Counter(v["role"]for v in sample)
                stats={k:sum(y[k]for y in sample)for k in
                    ("asked","target","approved","words","right","off","read","keep")}
                for x in sample:
                    _,_,_,messages,_=t.deck()[x["j"]]
                    assert t.pin(messages[t.BRANCH.index(key)])==x["prompt"]
                out.append(dict(seed=i,arm=a,method=m,branch=key,wording=idx,n=len(sample),**stats,
                    **{"expected"+str(k):intended[k]for k in range(8)},
                    **{"decision"+str(k):actions[k]for k in range(8)},proof=t.pin(sample)))
    return out


def check():
    records=analysis(list(rows("trials","topsail")))
    if sys.argv[1:]==["write"]:
        from report import output
        for j in range(0,len(records),336):output(f"topsail_roles_{j//336+1:03d}.csv",records[j:j+336])
    assert records==list(rows("roles","topsail"))
    focus=[r for r in records if r["arm"]=="rc" and r["method"]=="separate"]
    def stats(rows):return tuple(sum(r[k]for r in rows)for k in ("n","target","asked","approved","decision3","decision4"))
    for suffix in ("who","where"):
        q=[x for x in focus if x["branch"].endswith("_"+suffix)]
        print(suffix,stats(q),[stats([v for v in q if v["wording"]==j])[3]for j in range(6)])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
