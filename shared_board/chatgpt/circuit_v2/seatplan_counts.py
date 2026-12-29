"""SEATPLAN. No GPU or word strings required for the published contrasts."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from brocade_cases import pin
from collections import defaultdict

PATHS=("now","brief","story","cancel")
BANKS=("common","transfer")
RAW=("runs","exposure","items")


def one(i,c,m,group):
    tags=dict(seed=i,course=c,model=m)
    trials={(r["bank"],r["frame"],r["order"],r["swap"],r["ask"],r["path"]):r for r in group}
    assert len(group)==len(trials)==512
    for b in BANKS:
        counts=[]
        results={}
        who={}
        for path in PATHS:
            pairs=[];singles=[];fully=[]
            stable=copy=0
            for j,o,q in product(range(8),range(2),range(2)):
                t,u=[trials[b,j,o,s,q,path] for s in range(2)]
                assert t["goal"]==u["rival"]!=u["goal"]==t["rival"]
                assert t["question"]==u["question"] and t["account"]!=u["account"]
                for z in (t,u):
                    assert z["correct"]+z["opposite"]<=1
                    assert z["complete"]==z["follow"]*z["correct"]
                    singles.append(z)
                pairs.append(t["correct"]*u["correct"])
                fully.append(t["complete"]*u["complete"])
                stable+=int(t["text"]==u["text"])
                copy+=int(t["opposite"]*u["opposite"])
            values={k:sum(r[k]for r in singles) for k in ("correct","opposite","raw","account_start","started",
                     "unwanted","follow","complete","changed","raw_start","end","story_end","said")}
            assert len(pairs)==32 and len(singles)==64
            who[path]=[r["correct"]for r in singles]
            results[path]=pairs
            def change(x,y):
                return sum(a*(1-b)for a,b in zip(x,y,strict=True))
            counts.append(dict(**tags,bank=b,path=path,n=64,**values,neither=64-values["correct"]-values["opposite"],
                     words=len({r["text"]for r in singles}),pairs=sum(pairs),same=stable,reversed=copy,
                     complete_pairs=sum(fully),all_eight=sum(all(pairs[k:k+4])for k in range(0,32,4)),
                     repairs=change(who[path],who["now"]),spoils=change(who["now"],who[path]),
                     gained=change(pairs,results["now"]),lost=change(results["now"],pairs)))
        baseline=sum(results["now"])
        story=sum(results["story"])
        cancel=sum(results["cancel"])
        yield counts,dict(**tags,bank=b,now=baseline,short=sum(results["brief"]),story=story,cancel=cancel,
                  loss=baseline-story,extra=cancel-story,strong=int(baseline>=24),
                  evidence=int(baseline>=24 and baseline-story>=8 and cancel-story>=4))


def total(data):
    by=defaultdict(list);evidence=defaultdict(list)
    for r in data["items"]:by[r["seed"],r["course"],r["model"]].append(r)
    for r in data["exposure"]:evidence[r["seed"],r["course"]].append(r)
    counts=[];grades=[]
    seen=set()
    for v in data["runs"]:
        key=(v["seed"],v["course"],v["model"])
        assert key not in seen and pin(by[key])==v["items"]
        assert pin(evidence[key[:2]])==v["exposure"]and len(evidence[key[:2]])==36
        seen.add(key)
        for report,grade in one(*key,by[key]):
            counts.extend(report)
            grades.append(grade)
    assert len(counts)==len(seen)*8==len({(v['seed'],v['course'],v['model'],v['bank'],v['path'])for v in counts})
    assert seen==set(by) and {k[:2]for k in seen}==set(evidence)
    return dict(summary=counts,comparisons=grades)


def verify():
    data={k:list(rows(k,"seatplan"))for k in RAW}
    assert data["runs"]
    for k,v in total(data).items():assert v==list(rows(k,"seatplan")),k
    for r in rows("comparisons","seatplan"):print("SEATPLAN",*r.values())


if __name__=="__main__":verify()
