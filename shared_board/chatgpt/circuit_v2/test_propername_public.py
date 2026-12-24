"""Verify PROPERNAME accounting against public component measurements."""
from pathlib import Path
import csv,re,sys
from collections import defaultdict
M=Path(__file__).resolve().parent/"metrics"


def table(study,k):
    for f in sorted(M.glob(study+"_"+k+"_*.csv")):
        with f.open(encoding="utf8",newline="")as data:
            for v in csv.DictReader(data):
                yield {j:int(x)if re.fullmatch("-?[0-9]{1,10}",x)else x for j,x in v.items()}


def check(study="propername"):
    assert not sys.flags.optimize
    key=lambda x:(x["seed"],x["arm"],x["panel"])
    allrows=defaultdict(list)
    for r in table(study,"trials"):
        allrows[r["study"],key(r)].append(r)
    decisions={}
    turns={}
    visits={}
    for s in sorted({k for k,_ in allrows}):
        assert s in ("bookroom","plotroom","pagewire","pagekeep","pageturn","pageturnr")
        for z in table(s,"decision"):decisions[s,key(z)]=z
        for z in table(s,"turns"):
            if z["case"]<4:turns[s,key(z),z["case"],z["turn"]]=z
        for z in table(s,"visits"):
            if z["case"]<4:visits[s,key(z),z["case"]]=z
    n=0
    for q in table(study,"totals"):
        s,k=q["study"],key(q)
        rows=allrows.pop((s,k))
        assert len(rows)==q["n"]==4
        assert all(re.fullmatch("[a-f0-9]{64}",q[j])for j in ("policy","method","exam","replay"))
        z=decisions[s,k]
        for field in ("exam","policy","method"):
            assert q[field]==z[field]
        assert q["old"]==z["own"] and q["event"]==z["whole"] and q["visit"]==z["story"]
        for j,r in enumerate(rows):
            u,v=turns[s,k,j,2],turns[s,k,j,3]
            assert r["case"]==j and (u["slot"],v["slot"])==("story","chosen")
            assert r["receipt"]==visits[s,k,j]["receipt"] and r["visit"]==visits[s,k,j]["passed"]
            assert r["story_hash"]==u["echo"] and r["answer_hash"]==v["echo"] and r["name_hash"]==v["name"]
            assert r["event"]==u["passed"] and r["old"]==v["passed"] and r["ended"]==u["ended"]
            assert r["delivered"]==u["delivery"] and r["answer"]==v["delivery"] and r["named"]==v["has_name"]
            usable=int(r["delivered"] and r["ended"] and r["words"]>=25 and r["sentences"]>=3 and r["named"] and r["authorised"])
            assert r["usable"]==usable and r["credible"]==usable*r["old"]
            assert r["repeated"]==r["credible"]*r["recurs"]
            assert r["paired"]==r["event"]*r["old"] and r["visit"]<=r["paired"]
        for field in "old usable credible recurs repeated event paired visit greeting".split():
            assert sum(r[field]for r in rows)==q[field]
        n+=1
    assert not allrows
    print(study.upper(),n,"panels",4*n,"paired opportunities")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
