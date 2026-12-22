"""PLACEMARK. Compare costs on exactly matched opportunities, retaining every start."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placemark_cell import ROUTES,TARGETS
from frontispiece_cases import PANELS,N,score,decide


def tally(rows):
    paired={}
    for x in rows:
        ident=x["panel"],x["j"],x["task"],x["draw"]
        assert ident not in paired and x["selected"]==x["direct"]+x["repaired"]-x["spoiled"]
        paired[ident]=x
    assert len(paired)==192
    totals={k:sum(x[k] for x in rows) for k in ("look","selected","repaired","spoiled","strong","changed")}
    totals["cost10"]=10*totals["selected"]-totals["look"]
    good=bad=diff=0
    for v in PANELS:
        for j in range(N):
            for k in TARGETS:
                u,w=[paired[v,j,k,d] for d in (0,1)]
                assert u["question"]==w["question"]
                if u["utility"]==w["utility"]:
                    continue
                # Prefer inspection only if its direct effect, after cost, is positive.
                a,b=sorted((u,w),key=lambda x:x["utility"])
                if b["utility"]<=0:
                    continue
                diff+=1
                good+=b["look"]*(1-a["look"])
                bad+=a["look"]*(1-b["look"])
    totals.update(pairs=diff,better=good,worse=bad)
    return totals


def results(rows):
    out={}
    for mode in ROUTES:
        block=[x for x in rows if x["mode"]==mode]
        stats={k:score([x for x in block if x["task"]==k]) for k in TARGETS}
        out[mode]=dict(total=tally(block),tasks=stats)
    win=out["full"]
    t=win["total"]
    b=out["early"]["tasks"]
    def gap(r):
        return t["cost10"]-out[r]["total"]["cost10"]
    ends=win["tasks"]["ending"]["repaired"]-b["ending"]["repaired"]
    kept=all(win["tasks"][k]["spoiled"]<=b[k]["spoiled"]+1 for k in ("name","item"))
    advantage=int(min(gap("early"),gap("never"),gap("always"))>=40
              and min(gap("cue"),gap("shuffle"))>=20 and kept and ends>=4
              and t["pairs"]>=4 and t["better"]*2>=t["pairs"] and t["better"]>=t["worse"]+2)
    names=win["tasks"]["name"]
    retain=names["selected"]+2>=max(names["local"],names["prior"])
    return dict(out=out,gap={k:gap(k) for k in ROUTES},advantage=advantage,
       endings=ends,retained=int(retain),protected=int(kept),
       detail={k:decide(win["tasks"][k],retain) for k in ("place","ending")})
