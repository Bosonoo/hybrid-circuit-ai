"""Crossings and spoil counts from the supplied public table alone."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_mandate_public import check as prior,table,ARMS
from mandater_totals import tally


def check():
    prior("mandater")
    read=lambda k:list(table("mandater",k))
    old={(r["seed"],r["arm"]):r for r in table("mandate","fits")}
    new={(r["seed"],r["arm"]):r for r in read("fits")}
    proof=read("evidence")
    cases=read("crossed")
    assert len(proof)==len(new)and len(cases)==2048*len(proof)
    values={}
    for r in cases:
        for mode in ("earlier","revised"):
            for view in ("alone","full"):
                k=mode+"_"+view
                p=[float(r[k+"_"+side])for side in ("quiet","text","draw")]
                assert min(p)>=0 and max(p)<=1 and abs(sum(p)-1)<1.e-6 and p[r[k]]==max(p)
                idx=(r["seed"],r["arm"],mode,r["bare"])
                if view=="alone":assert values.setdefault(idx,r[k])==r[k]
    tests=[]
    for r in proof:
        i,a=r["seed"],r["arm"]
        x,y=old[i,a],new[i,a]
        assert r["previous"]==x["after"] and r["updated"]==y["after"]
        assert r["parent"]==x["repeat"]and r["source"]==y["report"]and r["holdout"]==y["second"]
        for k in ("seed","arm","index","n","test","before","inputs","label","steps","batch"):
            assert x[k]==y[k],k
        tests.extend(tally(cases,i,a))
    assert tests==read("splits")
    print("MANDATER",len(cases),"held trials",sum(q["gate"]for q in tests if q["context"]=="all"),"new gates")


if __name__=="__main__":check()
