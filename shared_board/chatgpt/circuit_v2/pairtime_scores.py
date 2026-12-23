"""PAIRTIME. Exact matched-time interventions on published RELAYTIMER rows."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from relaytimer_totals import FULL,KINDS
from test_relaytimer_public import rows


def at(x,d):
    assert 1<=d<=8 and 0<=x["mask"]<=255
    return (x["mask"]>>(d-1))&1


def pair(z,match):
    for x,y in sorted(z.items()):
        j,w,k,r=x
        if r:continue
        other=w^((w>>1)&1)if match else w
        twin=z[j,other,k,1]
        if match:assert twin["gold"]==y["gold"]
        yield y,twin


def insist(a,b):
    return int(bool(a)and not b)


def swap(pairs):
    n=correct=reverse=different=later=early=repairs=spoils=0
    same=complete=other=gained=lost=0
    direct=indirect=cost=swapped=deadline=0
    for a,b in pairs:
        x,y=a["d"],b["d"]
        normal=(at(a,x),at(b,y))
        flip=(at(a,y),at(b,x))
        assert normal==(a["ok"],b["ok"])
        n+=1
        correct+=sum(normal)
        reverse+=sum(flip)
        different+=x!=y
        later+=y>x
        early+=x>y
        repairs+=sum(insist(v,u)for v,u in zip(normal,flip,strict=True))
        spoils+=sum(insist(u,v)for v,u in zip(normal,flip,strict=True))
        same+=a["gold"]==b["gold"]
        complete+=all(normal)
        other+=all(flip)
        gained+=insist(all(normal),all(flip))
        lost+=insist(all(flip),all(normal))
        direct+=x
        indirect+=y
        cost+=x+y
        swapped+=y+x
        deadline+=int(x==8)+int(y==8)
    assert correct-reverse==repairs-spoils and complete-other==gained-lost
    assert cost==swapped==direct+indirect and later+early==different
    return dict(pairs=n,same=same,total=cost,direct_calls=direct,indirect_calls=indirect,
                eighth=deadline,different=different,later=later,earlier=early,
                correct=correct,swapped=reverse,repair=repairs,spoil=spoils,
                both=complete,exchange=other,gain=gained,loss=lost)


def fixed(items):
    by={k:[v for v in items if v["kind"]==k]for k in KINDS}
    matrix={(k,d):sum(at(z,d)for z in group)for k,group in by.items()for d in range(1,9)}
    costs=sum(z["d"]for z in items)
    scores=[]
    for t in product(range(1,9),repeat=len(KINDS)):
        used=sum(len(by[k])*d for k,d in zip(KINDS,t,strict=True))
        if used>costs:continue
        right=sum(matrix[k,d]for k,d in zip(KINDS,t,strict=True))
        scores.append((-right,used,t))
    minus,passes,ds=min(scores)
    return dict(schedules=len(scores),most=-minus,used=passes,**dict(zip(KINDS,ds,strict=True)))


def caps(items):
    for d in range(1,9):
        cost=early=ok=fixed=repair=spoil=0
        for a in items:
            k=min(d,a["d"])
            cost+=k
            early+=k<a["d"]
            z=at(a,k)
            ok+=z
            fixed+=at(a,d)
            repair+=insist(a["ok"],z)
            spoil+=insist(z,a["ok"])
        assert ok+repair-spoil==sum(x["ok"]for x in items)
        yield dict(cap=d,all_at=fixed,used=cost,limited=early,ok=ok,repair=repair,spoil=spoil)


def study(t,i,items,outputs):
    if not outputs:return
    assert len(items)==len(outputs)==5856 and items.keys()==outputs.keys()
    for panel in FULL:
        group={}
        for j,r in items.items():
            if r["panel"]!=panel:continue
            key=r["group"],r["world"],r["kind"],r["route"]
            assert key not in group and key[1]in range(8) and key[3]in (0,1)
            group[key]={**r,**outputs[j]}
        values=list(group.values())
        assert len(group)==1152
        header=dict(seed=i,panel=panel)
        schedules=fixed(values)
        for z in caps(values):t["caps"].append(dict(**header,**z))
        for match in (0,1):
            pairs=list(pair(group,match))
            assert len({z["j"]for p in pairs for z in p})==1152
            for k in KINDS+("all",):
                take=[p for p in pairs if k=="all"or p[0]["kind"]==k]
                e=swap(take)
                assert e["pairs"]==(576 if k=="all"else 192)
                t["exchange"].append(dict(**header,matched=match,kind=k,**e))
                if match and k=="all":
                    key=e["correct"]-e["swapped"]
                    more=e["correct"]-schedules["most"]
                    joint=e["both"]-e["exchange"]
                    good=int(key>=24 and more>=12 and joint>=12)
                    t["decision"].append(dict(**header,right=e["correct"],total=e["total"],
                                **schedules,extra=key,lead=more,joint=joint,passed=good))


def read(source=rows):
    tests={r["seed"]for r in source("exam")if r["verified"]and r["arm"]=="timed"}
    data=defaultdict(dict)
    results=defaultdict(dict)
    for r in source("items"):
        assert r["j"]not in data[r["seed"]]
        data[r["seed"]][r["j"]]=r
    for z in source("calls"):
        if z["arm"]=="timed":
            assert z["seed"]in tests and z["j"]not in results[z["seed"]]
            results[z["seed"]][z["j"]]=z
    t=defaultdict(list)
    for i in sorted(tests):study(t,i,data[i],results[i])
    assert len(t["decision"])==4*len(tests)
    return t


def emit():
    import report
    t=read()
    for k,v in t.items():
        if v:report.output("pairtime_"+k+".csv",v)
    print("PAIRTIME",len(t["decision"]),"replayed panels")


if __name__=="__main__":emit()
