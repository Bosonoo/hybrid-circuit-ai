"""Public pairing and regeneration from coded replies. No transcripts."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_swatchbook_public as p
from test_propername_public import table

LABELS=("native","attenuated","corrected","hold","no_rivet","no_rolling","neither","sham")
CACHE=p.deck()


def outcomes(rows):
    by={(v["case"],v["delay"]):v for v in rows}
    assert len(by)==len(rows)==384
    assert len(set((v["seed"],v["origin"])for v in rows))==1
    keys={k:rows[0][k]for k in ("seed","origin")}
    pair_scores=[]
    flags=defaultdict(list)
    for j in range(192):
        for d in (0,1):
            v=by[j,d]
            assert v["sham"]==v["native"]
            for mode in LABELS:
                x=v[mode]
                assert re.fullmatch("x[01]{3}[0123]{5}",x)
                if mode in LABELS[3:]:assert v["native"][:4]==x[:4]
                if d:assert by[j,0][mode][:3]==x[:3]
                for n,k in enumerate(p.QUESTIONS):
                    flags[mode].append(dict(case=j,delay=d,ask=k,
                        hello=int(x[1]),name=int(x[2]),pause=int(x[3]),result=int(x[4+n]),
                        trace=v["trace"],**p.tag(keys["seed"],mode,0)))
    for mode in LABELS:
        a=p.analyse(flags[mode],p.tag(keys["seed"],mode,0))
        for q in a["counts"]:
            subset=[r for r in rows if r["delay"]==q["delay"] and CACHE[r["case"]]["style"]==q["style"]]
            assert len(subset)==96
            pair=lambda x:x[5:7]=="01"
            sub=[r[mode] for r in subset]
            repair=lambda ref:sum(pair(r[mode])and not pair(r[ref])for r in subset)
            spoil=lambda ref:sum(not pair(r[mode])and pair(r[ref])for r in subset)
            tot=lambda v:v[5]=="0" or v[6]=="1"
            assert sum(pair(x)for x in sub)==q["names_both"]
            same=sum(v[5]==v[6]and v[5] in "01"for v in sub)
            other=sum(v[5]=="1"and v[6]=="0"for v in sub)
            unknown=sum("2"in v[5:7]or"3"in v[5:7]for v in sub)
            assert other+unknown+same+q["names_both"]==96
            assert repair("native")-spoil("native")==sum(pair(r[mode])-pair(r["native"])for r in subset)
            pair_scores.append(dict(origin=keys["origin"],**q,same=same,swapped=other,
                neither_or_cut=unknown,unfinished=sum("3"in x[5:7]for x in sub),
                individuals=sum(tot(x)+pair(x)for x in sub),
                repairs=repair("native"),spoils=spoil("native"),
                fixes_over_discount=repair("attenuated"),losses_over_discount=spoil("attenuated")))
    return pair_scores


def comparison(values):
    totals=[]
    for mode in LABELS:
        subset=[v for v in values if v["arm"]==mode]
        assert len(subset)==4
        key={k:subset[0][k]for k in ("seed","origin","arm")}
        sums={k:sum(v[k]for v in subset)for k in (
            "names_both","individuals","same","swapped","neither_or_cut","unfinished","people",
            "whole","positions","repairs","spoils","fixes_over_discount","losses_over_discount")}
        special=mode=="corrected" and sums["repairs"]-sums["spoils"]>=39 and (
                sums["fixes_over_discount"]-sums["losses_over_discount"]>=39) and all(
                v["repairs"]>=v["spoils"] and v["fixes_over_discount"]>=v["losses_over_discount"]
                for v in subset)
        totals.append(dict(**key,**sums,gate=int(special)))
    return totals


def proof():
    tags=lambda v:(v["seed"],v["origin"])
    sets=list(table("redress","runs"))
    baselines={tags(v)for v in sets}
    assert baselines and len(baselines)==len(sets)
    assert baselines<={(1,"instruction_following"),(1,"bluelift"),(1,"parent"),(2,"parent"),(3,"parent")}
    cases=list(table("redress","items"))
    assert len(cases)==len(sets)*384
    panels=[]
    total=[]
    for v in sets:
        assert v["match"]==1 and v["ticks"]>0
        for k in ("first","second","source","writer","tape","trace"):
            assert re.fullmatch(r"[a-f0-9]{64}",v[k])
        entries=[r for r in cases if tags(r)==tags(v)]
        assert p.b.digest(entries)==v["trace"]
        rows=outcomes(entries)
        panels+=rows
        totals=comparison(rows)
        if v["origin"]=="instruction_following":assert totals[0]["same"]==225
        if v["origin"]=="bluelift":assert totals[0]["same"]==306
        base=list(table("calico"if v["origin"]=="parent"else "swatchbook","counts"))
        for row in rows[:4]:
            last,=[r for r in base if r["seed"]==row["seed"]and r["arm"]==row["origin"]
                    and row["style"]==r["style"] and r["delay"]==row["delay"]]
            for k in ("hello","name","names_both","people","positions","whole"):
                assert row[k]==last[k]
        total+=totals
    assert panels==list(table("redress","panels"))and total==list(table("redress","scores"))
    print("REDRESS",len(sets),"frozen writers",len(cases),"matched rows",sum(v["gate"]for v in total),"signals")


if __name__=="__main__":proof()
