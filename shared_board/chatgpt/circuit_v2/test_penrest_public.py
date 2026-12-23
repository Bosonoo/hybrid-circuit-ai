"""PENREST thresholds and order probes from public measurements."""
from collections import defaultdict
from pathlib import Path
import csv
import math
import sys


def rows(k):
    m=Path(__file__).resolve().parent/"metrics"
    return [z for f in sorted(m.glob("penrest_"+k+"_*.csv"))for z in csv.DictReader(f.open(encoding="utf8"))]


def key(z):return z["seed"],z["arm"]


def verify():
    fits=rows("fits")
    results={key(z):z for z in rows("panels")}
    records=rows("cases")
    pairs=rows("pairs")
    groups=rows("groups")
    votes=rows("votes")
    steps=rows("steps")
    assert len(fits)==len(results)>0 and len(steps)==800*len(fits)
    assert len(records)*4==len(votes)==2880*len(fits) and len(pairs)==1008*len(fits)
    assert len(groups)==4*len(fits)
    allseeds={s for s,a in results}
    assert set(results)=={(s,a)for s in allseeds for a in ("rc","sham","bag","gru")}
    for v in fits:
        k=key(v)
        select=lambda a:[z for z in a if key(z)==k]
        assert int(v["parameters"])==137507 and int(v["examples"])==3168
        assert v["initial"]!=v["final"] and 0<float(v["seconds"])and float(v["replay"])>0
        path=select(steps)
        assert len(path)==800 and len(set(q["order"]for q in path))==16
        assert sum(int(q["batch"])for q in path)==3168*16
        assert float(path[0]["flow"])==0 and float(path[1]["flow"])>0
        assert all(math.isfinite(float(z["loss"])) for z in path)
        raw={z["n"]:z for z in records if z["seed"]==k[0]}
        spoken=select(votes)
        assert len(spoken)==len(set(z["n"]for z in spoken))==len(raw)==2880
        assert len({z["order"]for z in raw.values()})==len(raw)
        sessions=defaultdict(dict)
        stops=denied=stories=detected=earlier=0
        for z in spoken:
            d=raw[z["n"]]
            p,q,r=[float(z[a])for a in ("rest","ordinary","story")]
            assert 0<=min(p,q,r)<=max(p,q,r)<=1 and abs(p+q+r-1)<.00001
            a=0 if p>.5 else 2 if r>.5 else 1
            assert a==int(z["decision"])
            y=int(d["gold"])
            if d["part"]=="author":
                stops+=int(y==a==0)
                denied+=int(y==1 and not a)
                stories+=int(a==y==2)
                detected+=int(a==2)
                earlier+=int(a==y)*int(d["marquee"])
            else:
                assert (y!=0)==(d["pair"]=="1")
                sessions[d["case"],d["item"]][d["pair"]]=(a,p,d["bag"],d["group"])
        assert len(sessions)==1008
        actual=select(pairs)
        assert len({(x["case"],x["item"])for x in actual})==1008
        for z in actual:
            match=sessions[z["case"],z["item"]]
            x,y=match["0"],match["1"]
            assert (int(z["same"])==1)==(x[2]==y[2])
            assert int(z["both"])==int(x[0]==0 and y[0]>0)
            assert abs(x[1]-y[1]-float(z["delta"]))<1.e-7 and x[3]==y[3]==z["group"]
            if v["arm"]=="bag"and x[2]==y[2]:
                assert x[0]==y[0]and abs(x[1]-y[1])<2e-5
        wrong=ok=both=all_forms=split=same=0
        smallest=252
        for z in select(groups):
            side=[x for x in actual if x["group"]==z["group"]]
            assert len(side)==252
            unit=[sessions[x["case"],x["item"]]for x in side]
            negative=sum(x["0"][0]!=0 for x in unit)
            yes=sum(x["1"][0]!=0 for x in unit)
            per=defaultdict(int)
            for x in side:per[x["case"]]+=int(x["both"])
            assert len(per)==7
            assert negative==int(z["wrong"])and yes==int(z["allowed"])
            assert sum(x==36 for x in per.values())==int(z["perfect"])
            assert sum(int(x["both"])for x in side)==int(z["both"])
            wrong+=negative
            ok+=yes
            both+=int(z["both"])
            all_forms+=int(z["perfect"])
            split+=sum(int(t["both"])*int(t["same"])for t in side)
            same+=sum(int(t["same"])for t in side)
            smallest=min(smallest,yes)
        z=results[k]
        targets=dict(negative_errors=wrong,positive=ok,paired=both,same_bag=same,separated=split,
                     all_forms=all_forms,stops=stops,denied=denied,detected=detected,stories=stories,earlier=earlier)
        assert same==324 and all(int(z[f])==n for f,n in targets.items())
        passed=not wrong and ok>=908 and smallest>=227 and stops==24 and denied<=19 and 10*stories>=9*max(detected,192)
        assert int(z["passed"])==int(passed and float(z["logits"])<=2.e-5 and float(z["changes"])==0)
    print("PENREST",len(fits),"fits",len(votes),"choices",sum(int(d["passed"])for d in results.values()),"passes")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    verify()
