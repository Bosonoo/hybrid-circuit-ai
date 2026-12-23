"""Public arithmetic for FOLDOUTR. Read outcome masks, no model required."""
import csv
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent/"metrics"


def rows(name):
    with (BASE/("foldoutr_"+name+".csv")).open(encoding="utf8")as f:
        yield from csv.DictReader(f)


def main():
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    def index(table,fields):
        a={}
        for row in rows(table):
            k=tuple(row[f]for f in fields)
            assert k not in a
            a[k]=row
        return a
    f=("seed","face")
    runs=index("runs",(*f,"layout"))
    views=index("views",(*f,"arm"))
    y=index("results",(*f,"layout","arm"))
    gates=index("decision",(*f,"arm"))
    assert runs and len(y)==9*len(runs)
    for k,v in views.items():
        assert int(v["active"])<=95 and int(v["size"])==49400
        if k[-1]in ("prose","keys"):assert int(v["different"])==0
        if k[-1]in ("keys","keyshuffle"):assert int(v["cells"])==95==int(v["active"])
    for t,rec in runs.items():
        assert rec["from_view"]==views[(*t[:2],"prose")]["source"]
        a=y[(*t,"wide")]
        assert y[(*t,"card")]["pieces"]=="867"and a["order"]==y[(*t,"gone")]["order"]
        if t[2]in ("0","1"):assert a["pieces"]=="867"
        base=int(a["correct"],16)
        for k,r in y.items():
            if k[:3]!=t:continue
            assert r["n"]==r["controls"]=="867"
            n=int(r["correct"],16)
            ids=int(r["symbols"],16)
            assert n.bit_length()<=867 and ids&n==ids
            assert n.bit_count()==int(r["pieces"]) and ids.bit_count()==int(r["match"])
            assert sum(int(r[c])for c in ("common","novel","retained","later"))==n.bit_count()
            assert (n&~base).bit_count()==int(r["improved"])
            assert (base&~n).bit_count()==int(r["damaged"])
            assert int(r["different"])>=(base^n).bit_count()
            assert int(r["distinct"])+int(r["merged"])<=192==int(r["quartets"])
            assert 0<=int(r["missed"])<=int(r["omissions"])<=867
            assert all(2*int(r["distinct"])<=int(r[m])<=384 for m in ("device","job"))
            if n.bit_count()==867:assert r["distinct"]=="192"
            if ids.bit_count()==867:assert r["characters"]==r["total"]
    for k,d in gates.items():
        f=k[:2]
        new=y[(*f,k[1],k[2])]
        sham=y[(*f,k[1],"shuffled"if k[2]=="prose"else "keyshuffle")]
        gain=int(new["pieces"])-int(sham["pieces"])
        loss=sum(int(y[(*f,l,k[2])]["damaged"])for l in ("0","1"))
        assert (gain,loss)==(int(d["gain"]),int(d["old_damage"]))
        assert new["pieces"]==d["new"] and sham["pieces"]==d["contrast"]
        ok=(int(new["match"])==867 and all(int(y[(*f,l,k[2])]["match"])==867 for l in ("0","1"))and gain>=434)
        assert int(d["passed"])==int(ok)
    print("FOLDOUTR",len(views),"supports",len(runs),"replayed layouts",len(gates),"decisions")


if __name__=="__main__":main()
