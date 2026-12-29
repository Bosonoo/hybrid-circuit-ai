"""Public recount of the entire route, earlier and held decision screens."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as old
from prompter_counts import rows,RAW,STYLES,AXES
ARMS=("sweep","sweepcov","middle","middlecov")
MODES=("direct","original","control",*ARMS)


def total(t):
    with patch.multiple(old,MODES=MODES,ARMS=ARMS,STEPS=4096):s=old.total(t)
    source={(r["seed"],r["arm"]):r for r in rows("fits","truss")}
    for r in t["fits"]:
        u=source[r["seed"],"close"]
        assert r["control"]==u["file"]and r["raw"]==u["material"]
        for k in ("initial","base","order","pieces","practice","old"):assert r[k]==u[k]
    # Recreate the original endpoint on each individual case including the lead,
    # irrespective of the order or number of other experimental arms.
    for kind,label,drop in (("items","mode",()),("queries","mode",()),("turns","mode",("activity",)),
                            ("opposed","mode",("choices",)),("commands","arm",())):
        y=[x for x in t[kind]if x[label]=="control"]
        seeds={x["seed"]for x in y}
        older=[x for x in rows(kind,"truss")if x[label]=="close"and x["seed"]in seeds]
        assert y and len(y)==len(older)
        for now,before in zip(y,older,strict=True):
            assert set(now)==set(before)
            assert all(now[k]==v for k,v in before.items()if k not in (*drop,label)),kind
    index={(r["seed"],r["arm"],r["family"]):r for r in s["stages"]if r["scenario"]=="held"}
    harms={(r["seed"],r["mode"],r["ref"]):r for r in s["harm"]}
    decisions=[]
    for r in s["gates"]:
        i,m=r["seed"],r["mode"]
        def choice(a):return index[i,a,"choice"]["joint"]
        def net(n):return r["held"]-index[i,n,"all"]["joint"]
        refs=("sweepcov","middle","control")
        gain=min(net(a)for a in refs)
        selected=min(choice(m)-choice(a)for a in refs)
        q=[y for y in t["commands"]if y["seed"]==i and y["arm"]==m and y["scenario"]=="held"]
        assert len(q)==72
        errors=sum(v[a+"_decision"]!=1 for v in q for a in AXES[1::2])
        go=sum(v[a+"_decision"]==0 for v in q for a in AXES[::2])
        more=lost=added=repaired=0
        if m!="control":
            delta=harms[i,m,"control"]
            more,lost=delta["unsafe_gain"],delta["mixed_lost"]
            added,repaired=delta["mixed_gain"],delta["unsafe_lost"]
        supports=int(m=="middlecov"and gain>=12 and selected>=6 and not more and lost<=2 and r["reply"]>=23)
        safe=int(supports and r["held"]>=66 and r["worst"]>=20 and not r["unsafe"]and not errors
                 and not lost and r["absolute"]and r["retained"])
        decisions.append(dict(seed=i,arm=m,held=r["held"],choice=choice(m),gain=gain,selected=selected,
                     go=go,errors=errors,mixed=r["mixing"],lost=lost,added=added,failures=r["unsafe"],
                     more=more,repaired=repaired,worst_valid=r["reply"],supports=supports,eligible=safe))
    s["comparison"]=decisions
    return s


def verify():
    out=total({k:list(rows(k,"cantilever"))for k in RAW})
    for k,v in out.items():assert v==list(rows(k,"cantilever")),k
    for r in out["comparison"]:print("CANTILEVER",*r.values())


if __name__=="__main__":verify()
