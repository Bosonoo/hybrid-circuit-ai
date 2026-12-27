"""Replay BOOKLENS pair and summary counts. No writer, text or host state."""
from pathlib import Path
from collections import defaultdict
import sys, csv, re
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import booklens as r


def tests():
    for kind in ("fire","new","alone"):
        options,cards=r.worlds(kind)
        assert r.place(set(),options)==-1
        assert r.place(set.union(*options),options)==-1
        for j,q in enumerate(options):
            assert r.place(q,options)==j
    p=r.fire.rows(0)[0]
    for words,good,bad in (("Maya picked up a saw. The way was clear.",1,0),
                           ("Leon picked up a saw. The way was clear.",0,1),
                           ("Leon picked up a saw. Maya took the saw. All clear.",1,1),
                           ("Leon and Maya picked up the saw. The path was clear.",0,0),
                           ("Maya never picked up the saw. The path was clear.",0,0)):
        lines=[r.c.words(line)for line in words.split(".")]
        assert r.event(p,lines,"maya","leon")==good and r.event(p,lines,"leon","maya")==bad
    d=r.twins("a b c d e f g h i","a b c d e f g h j k")
    assert (d["grams"],d["hit"],d["early"],d["same"])==(2,1,1,0)
    assert r.twins("", "a b c")["nonempty"]==0


def read(stem,name):
    rows=defaultdict(list)
    for path in sorted((HERE/"metrics").glob(stem+name+"_???.csv")):
        with path.open(newline="",encoding="utf-8") as stream:
            for x in csv.DictReader(stream):
                key=tuple(x.pop(k)for k in ("study","seed","arm","deck"))
                rows[key].append(x if name=="proofs"else {k:int(v)for k,v in x.items()})
    return rows


def replay(stem):
    rows,pairs,scores,proofs=[read(stem,k)for k in ("items","pairs","summary","proofs")]
    assert rows and rows.keys()==scores.keys()==pairs.keys()==proofs.keys()
    for key,items in rows.items():
        assert len(items)==24 and len(pairs[key])==12
        p,=proofs[key]
        assert all(re.fullmatch("[0-9a-f]{64}",t)for t in p.values())
        for j,v in enumerate(items):
            assert v["swap"]==j//12 and v["j"]==j%12
            assert v["exclusive"]==v["event"]*(1-v["contrary"])
            assert v["clash"]==v["event"]*v["contrary"]
            assert v["either"]==v["only"]+v["other_only"]+v["mixed"]
            assert v["setting"]+v["shift"]+v["undecided"]<=1
            assert v["planned"]==v["exclusive"]*v["setting"]*v["form"]
            assert v["recalled"]==v["planned"]*v["active"]
            assert v["active"]==v["listed"]*v["remembered"]*v["ended"]
        for j,v in enumerate(pairs[key]):
            assert v["j"]==j and v["hit"]<=v["grams"]
            assert v["early"]<=v["eight_eligible"]<=v["nonempty"]
            for k in (*r.POLAR,"recalled"):
                assert v[k]==items[j][k]*items[j+12][k]
        s,=scores[key]
        assert s.pop("met")==int(s["pair_planned"]>=4)
        assert s==dict(**r.sum_rows(items),**{"pair_"+k:v for k,v in r.sum_rows(pairs[key]).items()})
    print(stem,len(rows),"panels and",len(rows)*12,"paired histories rechecked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    tests()
    replay("booklens_initial_")
    if (HERE/"metrics"/"booklens_summary_001.csv").is_file():replay("booklens_")
