"""WICKLIVE. Compare actual revisions, no retrospective choice of draft or prefix."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cases import cases,named,audit,N,signature
from midstream_cases import STEP,LIMIT
from wick import potentials

PANELS=("return","single")
WIRES=("prior","shuffled")
ALL=("original",*WIRES)
KEYS=("long_done","late","screen","name","object","role","any_job","late_item","over",
      "valid","first100","varied","twin","ready","complete")


def seq(b):
    r=b["story"]
    z=r["ids"]+([3] if r["reason"]=="end" else [])
    assert 0<len(z)<=LIMIT
    return z


def compare(panel,old,now,arm,rates):
    assert arm in ALL and panel in PANELS
    base,_=audit(panel,old)
    rows,t=audit(panel,now)
    out=[]
    for o,z in zip(base,rows,strict=True):
        j,d=z["j"],z["draw"]
        left,right=old[d][j],now[d][j]
        a,b=seq(left),seq(right)
        assert left.get("opening")==right.get("opening") and a[:STEP]==b[:STEP]
        split=next((t for t,(x,y) in enumerate(zip(a,b)) if x!=y),None)
        assert split is not None or a==b
        who=cases(panel)[j]
        x,y=[named(panel,who,bk) for bk in [left,right]]
        pressure=potentials(right["story"]["ids"],rates)
        pos=(0 if arm=="prior" else 2)
        extra={} if arm=="original" else {k+"_gain":max(0,z[k]-o[k]) for k in KEYS}
        extra.update({k+"_loss":max(0,o[k]-z[k]) for k in KEYS})
        if not arm=="original":
            assert all(z[k]-o[k]==extra[k+"_gain"]-extra[k+"_loss"] for k in KEYS)
        track=dict(same_name=int(x==y),kept_name=int(bool(x) and x==y),
              changed=int(a!=b),first_change=(split+1 if split is not None else 0),
              available=int(len(b)>STEP),scheduled=int(arm!="original" and len(b)>STEP),
              response_ticks=max(0,len(b)-STEP),
              active_emissions=int((pressure[:,pos]>0).sum()) if arm!="original" else 0,
              signal_micro=int(round(1e6*pressure[:,pos].sum())) if arm!="original" else 0)
        out.append(dict(**z,**track,**{k+"_gain":extra.get(k+"_gain",0) for k in KEYS},
                        **{k+"_loss":extra[k+"_loss"] for k in KEYS}))
    assert len(out)==2*N
    return out,t


def total(rows):
    return {k:sum(x[k] for x in rows) for k in rows[0] if k not in ("j","draw","proof","first_change")}


def checks(rows):
    assert set(rows)==set(ALL) and all(len(x)==4*N for x in rows.values())
    a,b,s=[total(rows[arm]) for arm in ALL]
    g={k:b[k]-a[k] for k in ("screen","long_done","late","name","object","role")}
    g["against"]=b["screen"]-s["screen"]
    g["prose"]=int(g["screen"]>=4 and g["against"]>=3)
    g["retained"]=int(min(g["long_done"],g["late"])>=-3 and min(g[k] for k in ("name","object","role"))>=-2)
    g["passed"]=g["prose"]*g["retained"]
    return g
