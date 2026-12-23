"""TOWLINER. Audit predicted codes and counts from public records, without torch."""
from pathlib import Path
import csv
import sys
import re
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towliner_cases as c


def load(name):
    paths=sorted(Path(__file__).parent.glob("metrics/towliner_"+name+"_*.csv"))
    for f in paths:
        yield from csv.DictReader(f.open(encoding="utf-8-sig",newline=""))


def key(r):
    return int(r["seed"]),r["arm"],r["form"],0,r["branch"]


def main():
    assert not sys.flags.optimize
    registry={}
    for z in load("models"):
        i=int(z["seed"])
        assert i in (1,2,3) and int(z["steps"])==360
        assert int(z["parameters"])==(21619 if z["arm"]=="gru" else 21353)
        assert (z["storage"]=="34")== (z["arm"]=="gru")
        assert re.fullmatch("[a-f0-9]{64}",z["model"])
        registry[i,z["arm"]]=z
    assert registry
    target={}
    for i,_ in registry:
        if i in target:continue
        meta,data=c.data(i)
        assert registry[i,"link"]["training"]==meta["training"]
        target[i]=data[-1].reshape(-1,24,4,3)
    full=defaultdict(dict)
    def pack(a):
        assert re.fullmatch(r"[0-9]+(?:_[0-9]+){11}",a)
        v=list(map(int,a.split("_")))
        assert all(0<=k<131 for k in v)
        return [v[n:n+3]for n in range(0,12,3)]
    for row in load("patterns"):
        i,a,f,t,k=key(row)
        j=int(row["j"])
        group=full[key(row)]
        assert 0<=j<24 and j not in group and t in (0,1)
        truth=target[i][c.PANELS.index(f),j]
        desired=[truth[m^(k=="exchange")].tolist()for m in range(4)]
        assert pack(row["target"])==desired
        group[j]=pack(row["answers"]),desired
    results={}
    for row in load("totals"):
        i,a,f,t,k=idx=key(row)
        r=full[idx]
        assert set(r)==set(range(24)) and idx not in results
        assert (i,a)in registry
        hits=[[[int(u==v)for u,v in zip(lhs,rhs)]for lhs,rhs in zip(x,y)] for x,y in r.values()]
        for n,label in enumerate(("job","tool","effect")):
            assert sum(v[n]for g in hits for v in g)==int(row[label])
            assert sum(all(v[n]for v in g)for g in hits)==int(row[label+"4"])
            if n<2:assert sum(len({e[n]for e in x})==1 for x,y in r.values())==int(row[label+"_fixed"])
        assert sum(all(v)for g in hits for v in g)==int(row["together"])
        assert sum(all(all(v)for v in g)for g in hits)==int(row["full"])
        count=sum(all(all(v[:2])for v in g)for g in hits)
        assert count==int(row["pair"])
        old=full[i,a,f,t,"ordinary"]
        prev=sum(all(u[:2]==v[:2]for u,v in zip(old[j][0],r[j][1]))for j in range(24))
        assert count-prev==int(row["change"])
        if k=="exchange":
            assert all(x==[old[j][0][d^1]for d in range(4)]for j,(x,y)in r.items())
        if a!="gru" and f.endswith("_back"):assert r==full[i,a,f[:-5],0,k]
        if f=="prefer_tool":
            assert all(x==full[i,a,"prefer_job",0,k][j][0]for j,(x,y)in r.items())
        if a=="pool"and k=="erase":assert r==old
        results[idx]=row
    assert set(results)==set(full)
    rows=list(load("gates"))
    for g in rows:
        i,f,t=int(g["seed"]),g["form"],0
        old,s,b,m,r=[int(results[i,k,f,t,"ordinary"]["full"])for k in c.ARMS]
        assert [old,s,b,m,r]==[int(g[k])for k in c.ARMS]
        d=int(results[i,"link",f,t,"exchange"]["change"])
        assert d==int(g["exchange"])
        again=registry[i,"link"]["replay"]=="1"
        passed=int(s>=16 and min(s-b,s-m)>=8 and
            (not f.startswith("common") or d>=12) and again)if f in c.PANELS[:4] else -1
        assert int(g["passed"])==passed
        def top(arm,f):
            return sum(all(u==v for u,v in zip(x,y))for x,y in full[i,arm,f,0,"ordinary"].values())
        assert int(g["teaching"])==int(again and
            top("link","question")-top("original","question")>=8 and
            top("original","common")-top("link","common")<=2 and
            all(top("link","explicit"+k)>=16 for k in "12"))
    assert len(rows)==11*sum(r["complete"]=="1"and r["arm"]=="link"for r in registry.values())
    print("TOWLINER verified",len(registry),"models",len(results),"conditions",len(rows),"gate rows")


if __name__=="__main__":main()
