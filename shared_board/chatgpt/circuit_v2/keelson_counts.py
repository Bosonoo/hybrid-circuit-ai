"""KEELSON. Reproduce all matched count comparisons, including prior location losses."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargo_counts import PRIMARY,REVISED,SCENES,pin,rows,buckets

ARMS=("bank","focus","both","soft","hard","old","new")
KEYS=("initial","later",*ARMS,"old_pair","new_pair","named","switch")


def total(runs,items):
    assert runs
    src={r["seed"]:r for r in rows("runs","cargo")}
    base=buckets([r for r in rows("items","cargo")if r["mode"]=="register"],"seed","panel")
    output=[];gains=[];summary=[]
    groups=buckets(items,"seed")
    for run in runs:
        i=run["seed"]
        assert src[i]["exam"]==run["parent"]and src[i]["model"]==run["model"]
        a=groups[i,]
        assert len(a)==1680 and pin(a)==run["items"]
        parts=buckets(a,"panel")
        def hits(g):
            return {k:sum(r[k]for r in g)for k in KEYS}
        for p in SCENES:
            t=parts[p,]
            assert len(t)==48
            for x,y in zip(t,base[i,p],strict=True):
                assert (x["j"],x["initial"],x["later"],x["old_pair"])==(y["j"],y["internal"],y["later"],y["address"])
            output.append(dict(seed=i,panel=p,**hits(t)))
        for k,names in (("primary",PRIMARY),("revised",REVISED),("all",SCENES)):
            g=[v for v in a if v["panel"]in names]
            missed=[v for v in g if not v["later"]]
            summary.append(dict(seed=i,scope=k,n=len(g),miss=len(missed),**hits(missed),
                   bank_soft=sum(r["bank"]and r["soft"]for r in missed),
                   inaccessible=sum(not r["new"]and r["old"]for r in missed)))
            for w in ARMS:
                fixed=sum(r[w]for r in missed)
                harmed=sum(r["later"]>r[w]for r in g)
                gains.append(dict(seed=i,scope=k,arm=w,baseline=len(g)-len(missed),
                    gained=fixed,lost=harmed,total=sum(r[w]for r in g),delta=fixed-harmed))
    return dict(panels=output,branches=gains,misses=summary)


def verify():
    q=total(list(rows("runs","keelson")),list(rows("items","keelson")))
    for k,g in q.items():assert list(rows(k,"keelson"))==g,k
    for r in q["misses"]:
        if r["scope"]=="primary":print("KEELSON",r)


if __name__=="__main__":verify()
