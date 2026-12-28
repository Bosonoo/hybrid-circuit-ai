"""JOINERY. Conditional outcomes, reported separately from the registered release gate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from joinery_live_counts import verify


def table():
    all_items=[r for r in rows("items","vignette")if r["arm"]=="quick"]+list(rows("items","joinerylive"))
    t=buckets(all_items,"seed","arm","panel")
    measure="switch"
    for s in sorted({i for i,a,k in t if a=="link"}):
        current=t[s,"link",measure]
        assert len(current)==96
        for base in ("quick","lead"):
            prior=t[s,base,measure]
            assert all((a["cue"],a["side"],a["j"])==(b["cue"],b["side"],b["j"])
                       for a,b in zip(current,prior,strict=True))
            pairs=list(zip(prior,current,strict=True))
            for group in ("all","fixed","lost","both","neither"):
                def keep(a,b):
                    return group=="all"or group==( ("neither","fixed"),("lost","both") )[a["chosen"]][b["chosen"]]
                g=[(a,b)for a,b in pairs if keep(a,b)]
                result=dict(seed=s,base=base,subset=group,n=len(g))
                for k in ("story","first_problem","trace"):
                    result["same_"+k]=sum(a[k]==b[k]for a,b in g)
                for k in ("problem","action","effect","whole","later"):
                    result[k+"_up"]=sum(a[k]<b[k]for a,b in g)
                    result[k+"_down"]=sum(a[k]>b[k]for a,b in g)
                yield result


if __name__=="__main__":
    from report import output
    verify()
    t=list(table())
    output("joinerylive_transfer_001.csv",t)
    for r in t:
        if r["subset"]=="fixed":print(r)
