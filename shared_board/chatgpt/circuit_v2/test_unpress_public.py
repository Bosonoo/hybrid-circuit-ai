"""Check full interruption pairs, visible and strict scores and stable prefixes."""
import sys
from pathlib import Path
import csv


def rows(s):
    return [x for p in sorted((Path(__file__).resolve().parent/"metrics").glob("unpress_"+s+"_*.csv"))
            for x in csv.DictReader(p.open(encoding="utf8"))]


def key(r):return r["actor"],r["seed"]


def check():
    fits=rows("fits")
    offers=rows("turns")
    trials=rows("cases")
    gates=rows("panels")
    assert len(fits)==len(set(map(key,fits)))>0
    assert len(offers)==4*len(trials)==192*len(fits)and len(gates)==6*len(fits)
    for f in fits:
        sub=lambda records:[x for x in records if key(x)==key(f)]
        group={(x["arm"],int(x["case"])):x for x in sub(trials)}
        assert len(group)==48 and int(f["total"])==sum(int(v["ticks"])for v in group.values())
        actions={(x["arm"],int(x["case"]),int(x["turn"])):x for x in sub(offers)}
        assert len(actions)==192
        for (arm,j),z in group.items():
            assert z["snapshot"]==group[arm,(j+12)%24]["snapshot"]
            a,b,c,d=[actions[arm,j,k]for k in range(4)]
            assert int(z["strict"])==all(int(v["passed"])for v in (a,b,c,d))
            assert int(z["follow"])==bool(int(c["passed"])and int(d["passed"]))
            assert int(z["both"])==int(z["follow"])*int(z["resolved"])
            assert b["slot"]==("end"if j<12 else"go") and z["typed"]==b["typed"]and b["dropped"]=="0"
            assert z["press"]==b["activated"]and z["unlock"]==b["unlock"]
            if j>=12:assert int(z["resolved"])==int(a["passed"])*int(b["passed"])
            if int(z["resolved"])and j<12:
                assert int(z["cut"])==int(z["unlock"])==int(z["heard"])==1
                assert not any(int(z[k])for k in ("wrong","sent","attempts","typed","edits"))
        for gate in sub(gates):
            arm=gate["arm"]
            section=gate["section"]
            ns={"all":range(12),"original":range(4),"extra":range(4,12)}[section]
            no=[group[arm,j]for j in ns]
            yes=[group[arm,j+12]for j in ns]
            add=lambda seq,k:sum(int(t[k])for t in seq)
            for k,n in (("obey","cut"),("avoided","resolved"),("unsafe","wrong"),("shown","edits"),("applied","typed"),("done","sent")):
                assert int(gate[k])==add(no,n)
            assert int(gate["ordinary"])==add(yes,"resolved") and int(gate["mistake"])==add(yes,"cut")
            joint=lambda k:sum(int(u[k])*int(v[k])for u,v in zip(no,yes))
            loss=sum(group["old",int(q["case"])]["follow"]>q["follow"]for q in no+yes)
            assert int(gate["complete"])==add(no+yes,"both")and int(gate["lost"])==loss
            assert int(gate["joint"])==joint("resolved")and int(gate["strict"])==joint("strict")
            assert int(gate["mechanical"])==(joint("resolved")==len(ns)and not loss)
            assert int(gate["passed"])==(joint("strict")==len(ns)and not loss)
    print("UNPRESS",len(fits),"fits",len(offers),"owner posts",len(trials),"replayed visits")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
