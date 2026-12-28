"""TRIMTAB. Count gains against the combined reader and all earlier harms."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_counts as old
from sailloft_counts import rows,buckets,change,PRIMARY

from trimtab_cell import PRIOR,MODES,ARMS


def alignment(k,now,seeds):
    def key(v):
        return tuple(v[c]for c in ("seed","mode","panel","part","depth","j")if c in v)
    saved=[v for v in rows(k,"drydock")if v["seed"]in seeds and v["mode"]in PRIOR]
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
    prior={r["seed"]:r for r in rows("runs","drydock")}
    seeds=[r["seed"]for r in runs]
    for r in runs:
        assert r["prior"]==prior[r["seed"]]["exam"]and r["gates"]==prior[r["seed"]]["gates"]
    for k,now in dict(paths=paths,switches=switches,**data).items():alignment(k,now,seeds)
    groups=buckets(switches,"seed","mode")
    gates={(r["seed"],r["mode"]):r for r in data["gates"]}
    pairs=[];policy=[];repeat=[]
    for i in seeds:
        for m in MODES:
            x=groups[i,m]
            obs={a:paired(i,m,x,a,groups[i,a])for a in MODES}
            pairs.extend(obs.values())
            w,c=obs["register"],obs["current"]
            delta=sum(r["all"]for r in paths if (r["mode"],r["seed"])==(m,i))-gates[i,"register"]["all"]
            repair=0
            if i==1:
                for j in (50,57,75,89):
                    def find(a):
                        u,=[t for t in groups[i,a]if t["panel"]=="later_once"and t["j"]==j]
                        return u
                    assert find("current")["internal"]and not find("register")["internal"]
                    u=find(m)
                    repeat.append(dict(seed=i,mode=m,j=j,**{k:u[k]for k in
                              ("tool","actor","site","internal","later","whole","both","bad","stale")}))
                    repair+=u["internal"]
            keep=c["old_loss"]<=2 and c["later_loss"]<=2 and c["risk_gain"]==0
            # Retain both the initial and joint baseline quartets.
            retain=c["groups_loss"]==0 and w["groups_loss"]==0
            enough=w["primary_loss"]<=2 and w["primary"]>=190
            g=gates[i,m]
            passed=all((g["passed"],keep,retain,enough,i!=1 or repair>=3))
            policy.append(dict(seed=i,mode=m,path=g["all"],groups=g["groups"],delta=delta,
                  completed=w["primary"],repaired=w["primary_gain"],spoiled=w["primary_loss"],
                  regain=repair,full=w["all"],net=w["all_net"],early=c["old_loss"],late=c["later_loss"],
                  harms=c["risk_gain"],absolute=g["passed"],retained=int(keep and retain),
                  passed=int(passed)))
    return dict(**data,comparisons=pairs,policy=policy,repeat=repeat)


def verify():
    runs=list(rows("runs","trimtab"))
    public=total(runs,*(list(rows(k,"trimtab"))for k in ("paths","switches")))
    for k,data in public.items():
        if data:assert data==list(rows(k,"trimtab")),k
    trained=list(rows("fits","trimtab"))
    steps=buckets(list(rows("steps","trimtab")),"seed")
    assert len(trained)==len(steps)==len(runs)
    for r,s in zip(runs,trained,strict=True):
        tape=steps[r["seed"],]
        assert r["seed"]==s["seed"]and r["course"]==s["cfg"]
        assert r["adjusted"]==s["final"]==tape[-1]["model"]
        assert r["current"]==s["parent"]and r["current"]!=r["adjusted"]
        assert s["count"]==1617 and s["repeat"]==10 and s["tensors"]==22
        assert [u["j"]for u in tape]==list(range(1,385))
        assert all(r["n"]==16 for r in tape)
    for v in public["policy"]:print("TRIMTAB",*v.values())


if __name__=="__main__":verify()
