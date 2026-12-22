"""Recount the masked reading and apply the frozen minimum differences without drafts."""
from pathlib import Path
import csv
import sys
import re

ROOT=Path(__file__).resolve().parent/"metrics"
MAINS=("readable","assignment","continuity","development","ending")
FLAGS=("idea","contradiction","loop","cut")
NAMES={"original","shuffled","prior"}


def rows(n):
    with (ROOT/("bookclub_"+n+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check(second=False):
    assert not sys.flags.optimize
    d=rows("second_decision" if second else "decision")
    g=rows("second" if second else "grades")
    t=rows("second_totals" if second else "totals")
    s=rows("sites")
    cfg=rows("settings")
    assert 1<=len(d)<=len(cfg)<=3 and len(t)==3*len(d) and len(g)==18*len(d) and len(s)==6*len(cfg)
    assert len({z["seed"] for z in d})==len(d)
    complete={u["seed"] for u in cfg if int(u["complete"])}
    assert {v["seed"] for v in d}<=complete if second else {v["seed"] for v in d}==complete
    wanted=[("return",0,0),("return",1,5),("return",0,10),("single",1,2),("single",0,7),("single",1,9)]
    for decision in d:
        i=decision["seed"]
        cases=[r for r in s if r["seed"]==i]
        tab={}
        for j,k in enumerate(wanted,1):
            case=[z for z in cases if int(z["site"])==j]
            assert len(case)==1
            seq=[r for r in g if r["seed"]==i and int(r["site"])==j]
            assert {z["letter"] for z in seq}==set("ABC") and len(seq)==3
            assert {z["arm"] for z in seq}==NAMES and len({r["commitment"] for r in seq})==1
            for z in (seq+case):
                assert (z["panel"],int(z["draw"]),int(z["j"]))==k
            for z in seq:
                assert all(int(z[f]) in range(3) for f in MAINS)
                assert all(int(z[f]) in (0,1) for f in FLAGS)
                assert sum(int(z[f]) for f in MAINS)==int(z["total"])
                assert re.fullmatch("[a-zA-Z ,.'-]{25,250}",z["reason"])
                for f in ("article","commitment"):
                    assert re.fullmatch("[0-9a-f]{64}",z[f])
                tab[j,z["arm"]]=z
        sums={}
        for a in NAMES:
            tot,=[u for u in t if u["seed"]==i and u["arm"]==a]
            for f in (*MAINS,*FLAGS,"total"):
                sums[a,f]=sum(int(tab[j,a][f]) for j in range(1,7))
                assert sums[a,f]==int(tot[f])
        wins=sum(int(tab[j,"prior"]["total"])>max(int(tab[j,a]["total"]) for a in NAMES-{"prior"}) for j in range(1,7))
        assert wins==int(decision["wins"])
        for f in (*MAINS,"total"):
            assert int(decision[f])==sums["prior",f]-max(sums["original",f],sums["shuffled",f])
        good=wins>=4 and all(int(decision[f])>=k for f,k in (("total",12),("development",6),("readable",0),("assignment",0)))
        assert good==bool(int(decision["passed"]))
        print("BOOKCLUB",i,[sums[a,"total"] for a in ("original","prior","shuffled")],wins,good)


if __name__=="__main__" and sys.argv[1:]==["--public"]:
    check()
    check(True)
    a,b=rows("grades"),rows("second")
    for rec in rows("agreement"):
        i,k=rec["seed"],rec["measure"]
        tup=lambda r:(r["article"],r["site"],r["letter"],r["arm"])
        refs={tup(r):int(r[k]) for r in a if r["seed"]==i}
        gap=[int(r[k])-refs[tup(r)] for r in b if r["seed"]==i]
        assert len(gap)==int(rec["n"])==18 and gap.count(0)==int(rec["same"])
        assert sum(abs(t) for t in gap)==int(rec["absolute"])
        assert sum(t>0 for t in gap)==int(rec["above"]) and sum(t<0 for t in gap)==int(rec["below"])
