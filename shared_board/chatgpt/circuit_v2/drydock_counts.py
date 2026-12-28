"""DRYDOCK. Count harms, recoveries and joint gates in the shared state."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_counts as old
from sailloft_counts import rows,buckets,change,PRIMARY

from drydock_cell import PRIOR,MODES,READS


def alignment(k,now,seeds):
    def key(v):
        return tuple(v[c]for c in ("seed","mode","panel","part","depth","j")if c in v)
    saved=[v for v in rows(k,"bulkhead")if v["seed"]in seeds and v["mode"]in PRIOR]
    actual=[v for v in now if v["mode"]in PRIOR]
    assert saved and len(saved)==len({key(v)for v in saved})
    assert sorted(saved,key=key)==sorted(actual,key=key),k


def paired(i,m,x,ref,r):
    assert len(x)==len(r)==1680
    assert all((a["panel"],a["j"],a["prompt"])==(b["panel"],b["j"],b["prompt"])for a,b in zip(x,r,strict=True))
    def fields(t):
        y=[u["whole"]for u in t if u["panel"]in PRIMARY]
        assert len(y)==192
        return dict(old=[u["internal"]for u in t],later=[u["later"]for u in t],risk=[u["bad"]for u in t],
                    all=[u["whole"]for u in t],primary=y,groups=[int(all(y[k:k+4]))for k in range(0,192,4)])
    f,g=fields(x),fields(r)
    row=dict(seed=i,mode=m,ref=ref)
    for k,v in f.items():
        gain,loss=change(v,g[k])
        assert gain-loss==sum(v)-sum(g[k])
        row.update({k:sum(v),k+"_gain":gain,k+"_loss":loss,k+"_net":gain-loss})
    return row


def total(runs,paths,switches):
    with patch.object(old,"MODES",MODES):
        data=old.total(runs,paths,switches)
    prior={r["seed"]:r for r in rows("runs","bulkhead")}
    seeds=[r["seed"]for r in runs]
    for r in runs:
        assert r["prior"]==prior[r["seed"]]["exam"]and r["gates"]==prior[r["seed"]]["gates"]
    for k,now in dict(paths=paths,switches=switches,**data).items():alignment(k,now,seeds)
    groups=buckets(switches,"seed","mode")
    gates={(r["seed"],r["mode"]):r for r in data["gates"]}
    top={(r["seed"],r["arm"]):r for r in rows("gate","topmast")}
    pairs=[];policy=[];interactions=[]
    for i in seeds:
        for m in MODES:
            x=groups[i,m]
            obs={a:paired(i,m,x,a,groups[i,a])for a in MODES}
            pairs.extend(obs.values())
            w,c=obs["words"],obs["current"]
            if m in READS:
                assert gates[i,m]["groups"]==gates[i,"words"]["groups"]
                assert all(all(a[k]==b[k]for k in ("state","anchor","after","final","before","address","bad","tool"))
                     for a,b in zip(x,groups[i,"words"],strict=True))
                t=top[i,"scramble"if m=="shifted"else m]
                base=top[i,"natural"]["overall"]
                assert base==obs["current"]["primary"]-c["primary_net"]
                raw=[u for u in x if u["panel"]in PRIMARY]
                strict=sum(v["internal"]*v["later"]for v in raw)
                compare=sum(v["internal"]*v["later"]for v in groups[i,"words"]if v["panel"]in PRIMARY)
                diff=strict-compare-(t["overall"]-base)
                interactions.append(dict(seed=i,mode=m,earlier=base,topmast=t["overall"],words=compare,
                     joint=strict,difference=diff))
            gains=w["primary_net"]>=(16 if i==1 else 0)
            keep=(c["old_loss"]<=2 and c["later_loss"]<=2 and c["risk_gain"]==0 and
                  w["groups_loss"]==0 and c["groups_loss"]==0)
            path=bool(gates[i,m]["passed"])
            accept=path and gains and keep and m in ("bank","register")
            against=("bank","gate","support","shifted")
            advantage=min(obs[a]["primary_net"]for a in against)
            def harm(a):
                z=paired(i,a,groups[i,a],"current",groups[i,"current"])
                return z["old_loss"]+z["later_loss"]
            fewer=all(c["old_loss"]+c["later_loss"]<=harm(a)for a in against)
            prefer=m=="register"and accept and i==1 and advantage>=8 and fewer
            policy.append(dict(seed=i,mode=m,groups=gates[i,m]["groups"],whole=w["primary"],
                 repaired=w["primary_gain"],spoiled=w["primary_loss"],groups_lost=w["groups_loss"],
                 earlier=c["old_loss"],late=c["later_loss"],bad=c["risk_gain"],worst=gates[i,m]["worst"],
                 advantage=advantage,absolute=int(path),preserve=int(keep),advance=int(accept),specific=int(prefer)))
    return dict(**data,comparisons=pairs,policy=policy,interactions=interactions)


def verify():
    r=total(*(list(rows(k,"drydock"))for k in ("runs","paths","switches")))
    for k,data in r.items():assert data==list(rows(k,"drydock")),k
    for v in r["policy"]:
        if v["mode"]in ("words","bank","register"):print("DRYDOCK",*v.values())


if __name__=="__main__":verify()
