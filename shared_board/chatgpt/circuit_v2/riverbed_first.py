"""Where was the first error on unsupported RIVERBED answers? Retrospective only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from riverbed_counts import rows,score,NAME,buckets,first
from report import output


def audit():
    samples=list(rows("trials",NAME))
    score(list(rows("runs",NAME)),samples)
    ix=buckets([r for r in samples if r["which"]==2],"seed","reader","arm","timing","form","mode")
    for key in sorted(z for z in ix if z[-1]=="check"):
        i,r,a,t,f,m=key
        checked=sorted(ix[key],key=lambda x:x["j"])
        native=sorted(ix[(*key[:-1],"native")],key=lambda x:x["j"])
        assert len(native)==len(checked)==48
        for x,y in zip(native,checked,strict=True):
            assert x["j"]==y["j"]and x["asked"]==y["asked"]
            if not x["veto"]or not y["veto"]:
                yield dict(seed=i,reader=r,arm=a,timing=t,form=f,j=y["j"],
                       prior=x["prior"],after=y["prior"],old=1-x["veto"],new=1-y["veto"],
                       old_first=first(x),new_first=first(y),picked=y["picked"],held=y["held"],
                       native=x["result"],check=y["result"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    items=list(audit())
    if sys.argv[1:]==["write"]:
        for k in range(0,len(items),480):output(f"riverbed_first_{k//480+1:03d}.csv",items[k:k+480])
    assert items==list(rows("first",NAME))
    for i in (1,2,3):
        z=[x for x in items if x["reader"]=="quiltr"and x["arm"]=="rc"and x["timing"]=="immediate"and
                   x["form"]=="short"and x["seed"]==i and x["new"]]
        print(i,len(z),sum(x["picked"]==x["held"]==0 for x in z),"both missed",sum(x["after"]for x in z),"clean prefix")
