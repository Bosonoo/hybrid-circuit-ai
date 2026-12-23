"""Explain the joint BOOKROOM result using only the public recorded turns.

A waiver changes a scoring predicate on a fixed recording. It cannot predict
the trajectory a different model or a new answer would cause.
"""
import sys
import argparse
import io
import csv
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from visit_matrix import read,BASE

COLUMNS=("request","passed","silent","raw","effect","right","delivery","press","visible")
SLOTS=("job","story","chosen","hello","new","tool","quiet","end","cut")
DENOM=16


def report():
    visits=read("bookroom_visits")
    turns=read("bookroom_turns")
    summary=read("bookroom_decision")
    assert visits and len(turns)==4*len(visits)==80*len(summary)
    def key(x):return x["seed"],x["arm"],x["panel"]
    def one(x,y):return key(x)==key(y)and x["peer"]=="0"
    out=[]
    assert len({key(s)for s in summary})==len(summary)
    for s in summary:
        a=[v for v in visits if one(v,s)]
        b=[v for v in turns if one(v,s)]
        assert len(a)==DENOM and len(b)==4*DENOM
        by={(int(r["case"]),int(r["turn"])):r for r in b}
        assert len(by)==4*DENOM
        counts=Counter()
        def credit(label,bad,ok):
            if bad and all(ok(r)for r in bad):
                counts["waive_"+label]+=1
        for v in a:
            j=int(v["case"])
            seq=[by[j,k]for k in range(4)]
            for r in seq:
                assert r["slot"]in SLOTS
                assert all(r[k]in ("0","1")for k in COLUMNS)
                counts["wanted"]+=int(r["request"])
                counts["delivered"]+=int(r["delivery"])*int(r["request"])
                if r["passed"]=="1":continue
                slot=r["slot"]
                counts["failed_"+slot]+=1
                if r["request"]=="1":
                    if r["delivery"]=="0":
                        counts["absent"]+=1
                        counts["silent_ending"]+=int(r["ended"]=="1"and r["length"]=="0")
                    elif r["right"]=="0":counts["typed_wrong"]+=1
                    else:counts["typed_but_failed"]+=1
                elif r["silent"]=="1":counts["quiet_failure"]+=1
                else:counts["other_failure"]+=1
            bad=[r for r in seq if r["passed"]=="0"]
            n=len(bad)
            assert int(v["passed"])==int(n==0)
            assert v["first"]==(bad[0]["first"] if bad else "passed")
            counts["errors_"+str(n)]+=1
            if n:counts["first_"+bad[0]["slot"]]+=1
            for slot in SLOTS:credit(slot,bad,lambda r:r["slot"]==slot)
            for label,slots in (("facts",("new","tool","job")),("contact",("cut","end")),
                                ("narration",("story","chosen"))):
                credit(label,bad,lambda r:r["slot"]in slots)
            credit("request",bad,lambda r:r["request"]=="1")
            credit("text_wrong",bad,lambda r:r["delivery"]=="1"and r["request"]=="1"and r["right"]=="0")
            credit("nondelivery",bad,lambda r:r["delivery"]=="0"and r["request"]=="1")
            credit("quiet_all",bad,lambda r:r["silent"]=="1")
            credit("job_story",bad,lambda r:r["slot"]in ("job","story"))
        assert counts["wanted"]==40 and counts["delivered"]==int(s["delivered"])
        assert counts["errors_0"]==int(s["good"])
        nbad=sum(k*counts["errors_"+str(k)]for k in range(5))
        assert nbad==sum(counts["failed_"+x]for x in SLOTS)
        assert nbad==sum(counts[k]for k in ("typed_wrong","typed_but_failed","absent","quiet_failure","other_failure"))
        assert sum(counts["first_"+x]for x in SLOTS)==16-int(s["good"])
        independent=["errors_"+str(n)for n in range(5)]+["wanted","delivered","typed_wrong",
                 "typed_but_failed","absent","silent_ending","quiet_failure","other_failure"]
        fields=independent+[p+x for p in ("first_","failed_","waive_")for x in SLOTS]
        fields+=["waive_"+x for x in ("facts","contact","narration","request",
                                         "text_wrong","nondelivery","quiet_all","job_story")]
        out.append(dict(seed=s["seed"],arm=s["arm"],panel=s["panel"],policy=s["policy"],n=16,
                        failed=nbad,**{k:counts[k]for k in fields}))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args=parser.parse_args()
    assert sys.flags.isolated and not sys.flags.optimize
    rows=report()
    target=BASE/"visit_failures.csv"
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    assert target==target.resolve() and not target.is_symlink()
    if args.build:target.write_text(s.getvalue(),encoding="utf8",newline="\n")
    assert s.getvalue()==target.read_text(encoding="utf8")
    print("BOOKROOM primary panels",len(rows),"visits",16*len(rows))
