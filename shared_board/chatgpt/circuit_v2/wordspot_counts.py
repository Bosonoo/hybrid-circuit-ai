"""WORDSPOT. Observable receipts for item, person and place before the first word."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from promptbook_cases import BRANCH,pin,deck
VIEWS=("ordinary","displaced","evidence")


def total(runs,trials):
    table=[];matched=[];decisions=[]
    base=buckets(rows("items","promptbook"),"seed","j","branch")
    for r in runs:
        i=r["seed"]
        ref,=[s for s in rows("runs","promptbook")if s["seed"]==i]
        assert (r["parent"],r["model"])==(ref["exam"],ref["model"])
        data=[s for s in trials if s["seed"]==i]
        assert pin(data)==r["items"]
        assert [(z["j"],z["branch"],z["view"])for z in data]==[
            (j,b,v)for j in range(24)for b in BRANCH for v in VIEWS]
        for z in data:
            j,b=z["j"],z["branch"]
            assert z["target"]==deck()[j][2][BRANCH.index(b)][1]
            assert 0<=z["position"]<z["n"]<=52
            assert z["all_three"]==z["tool"]*z["who"]*z["site"]
            assert z["equal"]==int(z["signal"]==z["actual"])
            if z["view"]=="ordinary":assert z["equal"]
        for h in ("live","withdraw"):
            group=[s for s in data if (h=="live")==bool(s["target"]>=0)]
            sets=[[s for s in group if s["view"]==view]for view in VIEWS]
            neutral,drift,test=sets
            for view,panel in zip(VIEWS,sets,strict=True):
                assert all(z[k]==n[k]for z,n in zip(panel,neutral,strict=True)
                        for k in ("actual","who","site","current","read","next_primary","next_item","next_person","next_site"))
                def fixed(k):return sum(base[i,v["j"],v["branch"]][0][k]for v in panel)
                def condition(field):return sum(v[field]for v in panel)
                table.append(dict(seed=i,view=view,group=h,n=len(panel),
                    **{k:condition(k)for k in ("tool","who","site","all_three","next_item","next_person","next_site","equal")},
                    holder_site=sum(v["who"]*v["site"]for v in panel),
                    return_quiet=sum(v["next_primary"]==1 for v in panel),
                    parent_later=fixed("later"),parent_facts=fixed("facts"),parent_strict=fixed("strict")))
            for left,name in ((neutral,"ordinary"),(drift,"displaced")):
                for k in ("tool","all_three"):
                    plus=sum(v[k]>z[k]for v,z in zip(test,left,strict=True))
                    minus=sum(v[k]<z[k]for v,z in zip(test,left,strict=True))
                    matched.append(dict(seed=i,group=h,against=name,target=k,
                                       repairs=plus,losses=minus,delta=plus-minus))
            if h=="live":
                orig,sham,boost=[sum(z["tool"]for z in seq)for seq in sets]
                decisions.append(dict(seed=i,original=orig,displaced=sham,evidence=boost,
                    gain=boost-orig,over_displaced=boost-sham,
                    passed=int(boost>=160 and boost-orig>=48 and boost-sham>=32)))
    assert len(trials)==648*len(runs)
    return dict(summary=table,changes=matched,decision=decisions)


def verify():
    res=total(list(rows("runs","wordspot")),list(rows("trials","wordspot")))
    for k,v in res.items():assert list(rows(k,"wordspot"))==v,k
    for r in res["decision"]:print("WORDSPOT",r)
    return len(res["decision"])==3 and all(r["passed"]for r in res["decision"])


if __name__=="__main__":verify()
