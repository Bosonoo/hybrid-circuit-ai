"""Recompute content availability under supplied mixtures. Standard library only."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import sys


def rows(kind):
    for p in sorted((Path(__file__).parent/"metrics").glob("footlight_"+kind+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for x in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch(r"-?\d{1,9}",v)else v for k,v in x.items()}


def key(x):return x["seed"],x["family"],x["panel"],x["arm"]


def main():
    assert not sys.flags.optimize
    inputs={}
    src={(s["seed"],s["family"]):s for s in rows("sources")}
    qset=set()
    for x in rows("query"):
        k=x["seed"],x["family"]
        assert k in src and x["family"]!="gru"and (k,x["task"])not in qset
        qset.add((k,x["task"]))
        assert abs(sum(float(x["v"+str(n)])for n in range(16))-1.)<1.e-6
    assert len(qset)==3*sum(k[1]!="gru"for k in src)
    groups=defaultdict(list)
    for x in rows("items"):
        k=key(x)
        assert k[:2]in src and x["record"]==len(groups[k])
        code=(k[0],k[2],x["record"])
        assert inputs.setdefault(code,x["truth"])==x["truth"]
        assert -1<=x["issued"]<131 and 0<=x["top"]<131
        if x["issued"]>=0:assert x["stop"]
        groups[k].append(x)
    totals={}
    for p in rows("summary"):
        k=key(p)
        assert k not in totals
        totals[k]=p
        batch=groups[k]
        assert len(batch)==p["n"]==(96 if p["panel"]=="challenge"else 288)
        for j,z in enumerate(batch):
            flip=j+(3 if (j//3)%2==0 else -3)
            assert z["partner"]==batch[flip]["truth"]!=z["truth"]
        ok=[int(z["issued"]==z["truth"]and not z["tie"])for z in batch]
        assert p["chosen"]==sum(ok) and [p[q]for q in ("job","tool","effect")]==[sum(ok[n::3])for n in range(3)]
        assert p["donor"]==sum(z["issued"]==z["partner"] and not z["tie"]for z in batch)
        for tag,step in (("full",3),("whole",12)):
            assert p[tag]==sum(all(ok[j:j+step])for j in range(0,len(batch),step))
        assert p["no_stop"]==sum(1-x["stop"]for x in batch)
        assert p["bad"]==sum(x["issued"]<0 for x in batch)
        assert p["ties"]==sum(x["tie"]for x in batch)
        if p["arm"]=="exchange":
            original=groups[k[:3]+("probe",)]
            for n,x in enumerate(batch):
                alt=n+(3 if (n//3)%2==0 else -3)
                assert x["issued"]==original[alt]["issued"]
        if p["arm"] in ("all","plain"):
            assert all(len({x["raw"]for x in batch[n:n+3]})==1 for n in range(0,len(batch),3))
    assert set(totals)==set(groups)
    found=set()
    for r in rows("controls"):
        i,k=r["seed"],r["panel"]
        assert (i,k)not in found
        found.add((i,k))
        def t(arm,family="recent",col="chosen"):return totals[i,family,k,arm][col]
        assert t("probe")==r["mixture"] and t("probe",col="whole")==r["complete"]
        assert t("exchange",col="donor")==r["mixture"]==r["swapped"]
        assert t("plain")==r["ordinary"]and t("one")==r["one"]and t("all")==r["all_mean"]
        assert t("append")==r["appended"] and t("replace")==r["replaced"]
        assert t("replace","gru")==r["gru_replace"]
        assert r["lead"]==r["mixture"]-max(t("cyclic"),t("plain"))
        n=t("probe",col="n")
        assert n==r["n"]and r["primary"]==int(k!="challenge")
        passing=r["replayed"] and r["lead"]*5>=n and 100*r["mixture"]>=(80 if k=="common"else 65)*n
        assert bool(r["qualify"])==bool(passing and(k!="novel"or 5*r["swapped"]>=3*n))
    assert found=={(i,k)for i,_,k,_ in groups} and len(groups)==35*len(found)
    print("FOOTLIGHT",len(groups),"panels",sum(map(len,groups.values())),"individual probes")


if __name__=="__main__":main()
