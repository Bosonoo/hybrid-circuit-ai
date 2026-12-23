"""Recompute content availability under supplied mixtures. Standard library only."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import sys


def rows(kind,prefix="footlightr"):
    for p in sorted((Path(__file__).parent/"metrics").glob(prefix+"_"+kind+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for x in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch(r"-?\d{1,9}",v)else v for k,v in x.items()}


def key(x):return x["seed"],x["family"],x["method"]


def main():
    assert not sys.flags.optimize
    readings={(r["seed"],r["family"],r["panel"],r["record"]):r for r in rows("items","footlight")
              if r["arm"]=="probe"}
    models={}
    for r in rows("fits"):
        k=key(r)
        assert k not in models
        models[k]=r
        assert r["batch"]==36 and r["rows"]==2160 and r["parameters"]==48 and float(r["rate"])==.1
    lessons=defaultdict(list)
    for r in rows("steps"):
        k=key(r)
        assert r["step"]==1+len(lessons[k])
        assert float(r["loss"])>=0 and float(r["norm"])>=0
        assert 0<=r["hits"]<=36
        lessons[k].append(r)
    assert set(models)==set(lessons)
    for (i,a,k),v in models.items():
        rows1=lessons[i,a,k]
        assert len(rows1)==180
        if k=="aligned":
            assert all(z["same"]==36 for z in rows1)
        else:
            assert k=="scramble"and sum(z["same"]for z in rows1)<len(rows1)*22
            assert models[i,a,"aligned"]["drives"]==v["drives"]
            assert all(a["order"]==b["order"]for a,b in zip(rows1,lessons[i,a,"aligned"],strict=True))
    u=list(rows("query"))
    for r in u:assert abs(sum(float(r["v"+str(k)])for k in range(16))-1)<1e-6
    assert len(u)==3*len(models)
    groups=defaultdict(list)
    for r in rows("items"):
        k=key(r)
        ix=k,r["panel"],r["arm"]
        assert r["record"]==len(groups[ix])and k in models
        z=readings[k[0],k[1],r["panel"],r["record"]]
        assert (r["truth"],r["partner"])==(z["truth"],z["partner"])
        assert r["prior"]==int(z["truth"]==z["issued"] and not z["tie"])
        assert r["hit"]==int(r["truth"]==r["issued"]and not r["tie"])
        groups[ix].append(r)
    table={}
    for s in rows("summary"):
        k=key(s),s["panel"],s["arm"]
        assert k in groups and k not in table
        table[k]=s
        seq=groups[k]
        assert len(seq)==s["n"]==(96 if s["panel"]=="challenge"else 288)
        assert s["chosen"]==sum(z["hit"]for z in seq)
        assert s["donor"]==sum(not z["tie"]and z["partner"]==z["issued"]for z in seq)
        assert [s[t]for t in ("job","tool","effect")]==[sum(z["hit"]for z in seq[m::3])for m in range(3)]
        for label,d in (("whole",12),("full",3)):
            assert s[label]==sum(all(z["hit"]for z in seq[j:j+d])for j in range(0,len(seq),d))
        assert sum(z["prior"]<z["hit"]for z in seq)==s["repaired"]
        assert sum(z["prior"]>z["hit"]for z in seq)==s["spoiled"]
        if s["arm"]=="exchange":
            alt=groups[k[0],k[1],"probe"]
            assert all(row["issued"]==alt[j+(3 if j//3%2==0 else -3)]["issued"]for j,row in enumerate(seq))
    assert set(table)==set(groups)and len(table)==15*len(models)
    original={(x["seed"],x["panel"]):x for x in rows("controls","footlight")}
    for s in rows("controls"):
        i,p=s["seed"],s["panel"]
        def t(arm="probe",method="aligned"):return table[(i,"recent",method),p,arm]
        assert t()["chosen"]==t("exchange")["donor"]==s["answers"]==s["swapped"]
        assert t()["whole"]==s["complete"] and t("one")["chosen"]==s["one"]
        assert s["ordinary"]==original[i,p]["ordinary"]
        assert s["control"]==t(method="scramble")["chosen"]
        assert s["lead"]==s["answers"]-max(s["ordinary"],t("cyclic")["chosen"])
        n=s["n"]
        ok=s["lead"]*5>=n and (s["answers"]-s["control"])*10>=n and s["answers"]*100>=(80 if p=="common"else 65)*n
        assert (ok and bool(s["replayed"]))==bool(s["qualify"])
    print("FOOTLIGHTR",len(models),"mixture sets",len(table),"panels",sum(map(len,groups.values())),"readings")


if __name__=="__main__":main()
