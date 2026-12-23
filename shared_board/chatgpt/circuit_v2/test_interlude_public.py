"""Audit switches and opposite evidence from public tables, no dependencies."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
import math


def rows(k):
    root=Path(__file__).resolve().parent/"metrics"
    return [x for f in sorted(root.glob("interlude_"+k+"_*.csv"))for x in csv.DictReader(f.open(encoding="utf8"))]


def key(x):return x["seed"],x["arm"]


def check():
    m=rows("messages")
    t=rows("histories")
    sw=rows("votes")
    fits=rows("fits")
    stats=rows("panels")
    ends=rows("decision")
    steps=rows("steps")
    assert len(m)==len({x["order"]for x in m})==3270 and len(t)==9414
    assert all(int(r["msg"])==n for n,r in enumerate(m))
    keys=set(map(key,fits))
    assert keys==set(map(key,ends)) and len(fits)==len(ends)==len(keys)>0
    assert len(sw)==3270*len(keys) and len(stats)==6*len(keys)
    assert len(steps)==len(keys)*1088 and len({x["cases"]for x in fits})==1
    for s in {x["seed"]for x in fits}:
        group=[v for v in fits if v["seed"]==s]
        assert set(v["arm"]for v in group)=={"rc","gru","sham","bag"}
        for tag in ("inputs","practice","cases","files","ordinary","again"):
            assert len({a[tag]for a in group})==1
        assert len({a["labels"]for a in group if a["arm"]!="sham"})==1
        assert len({a["labels"]for a in group})==2
        for epoch in range(1,17):
            assert len({x["order"]for x in steps if x["seed"]==s and int(x["epoch"])==epoch})==1
    for fit in fits:
        mine=lambda a:[v for v in a if key(v)==key(fit)]
        assert int(fit["parameters"])==137507 and fit["start"]!=fit["final"]
        seq=mine(steps)
        assert [int(x["k"])for x in seq]==list(range(1,1089))
        assert all(int(x["n"])==64 and all(math.isfinite(float(x[c]))for c in ("flow","loss","norm"))for x in seq)
        assert float(seq[0]["flow"])==0 and float(seq[1]["flow"])>0
        z=mine(sw)
        assert [int(r["msg"])for r in z]==list(range(len(m)))
        ok=[]
        for a,b in zip(z,m):
            p=[float(a[s])for s in ("keep","replace","clear")]
            assert min(p)>=0 and abs(sum(p)-1.)<1.e-6 and int(a["decision"])==p.index(max(p))
            ok.append(a["decision"]==b["gold"])
        [final]=mine(ends)
        assert sum(ok)==int(final["correct_unique"])
        first={}
        apart=[]
        blocks=defaultdict(dict)
        for r in t:
            n=int(r["msg"])
            a=(r["form"],r["j"],r["d"])
            if a[0]=="pause":
                assert m[n]["gold"]=="0"
                apart.append(ok[n])
            elif r["kind"]=="-1":
                assert m[n]["gold"]=="1"
                first[a]=ok[n]
            else:
                k=int(r["kind"])
                assert int(m[n]["gold"])==(1,0,0,2)[k]
                blocks[a+(r["edit"],r["pattern"])][k]=n
        assert len(first)==192 and len(apart)==6 and len(blocks)==2304
        assert int(final["initial"])==sum(first.values())and int(final["pause"])==sum(apart)
        decision=all(first.values())and all(apart)and not int(final["changes"])and float(final["logits"])<=2.e-5
        n=sep=0
        assert len({(x["form"],x["edit"])for x in mine(stats)})==6
        for sub in mine(stats):
            subset=[(k,a)for k,a in blocks.items()if k[0]==sub["form"]and k[3]==sub["edit"]]
            assert len(subset)==384
            total=sum(first[key0[:3]]and all(ok[g[i]]for i in range(4))for key0,g in subset)
            correct=[sum(ok[g[j]]for _,g in subset)for j in range(4)]
            assert int(sub["groups"])==total
            assert correct==[int(sub[j])for j in ("revision","possible","elsewhere","withdraw")]
            same=[(g[0],g[j])for _,g in subset for j in (1,2)if m[g[0]]["bag"]==m[g[j]]["bag"]]
            got=sum(ok[a]and ok[b]for a,b in same)
            if key(fit)[1]=="bag":assert not got
            n+=len(same)
            sep+=got
            assert int(sub["identical"])==len(same)and int(sub["pairs"])==got
            passing=min(correct[:3])>=365 and correct[3]==384 and (sub["edit"]=="0"or total>=346)
            assert int(sub["passes_subtest"])==passing
            decision&=passing
        assert int(final["contrasts"])==n==1152 and int(final["both"])==sep
        assert int(final["passed"])==decision
    print("INTERLUDE",len(fits),"fits",len(sw),"unique decisions",sum(int(x["passed"])for x in ends),"passes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
