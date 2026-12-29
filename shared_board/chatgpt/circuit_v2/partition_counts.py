"""Public recount of role exchanges when the covariance terms change at a fixed read."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from swivel_counts import (summary,contrast,compare,CROSS,DESIGN,FAMILIES,ARMS,rows,
                           pin,block)
from midpoint_counts import masks

RAW=("runs","items")
MODES=("native","within","between","mean","sentence","shift")
PANEL="swivel"


def table(i,a,case,positions):
    assert len(positions)==24 and case in MODES
    out=[]
    for j,cells in enumerate(positions):
        assert len(cells)==4 and all(len(q)==24 for q in cells)
        y=[[z[:3]for z in q]for q in cells]
        s=[[z[3:]for z in q]for q in cells]
        slots={f"{prefix}{n}_{r}_{k}":t for prefix,g in (("p",y),("l",s))
               for n,row in enumerate(g)for r,values in enumerate(row)for k,t in enumerate(values)}
        out.append(dict(seed=i,arm=a,mode=case,panel=PANEL,index=j,text=pin(block(j)),
                readout=pin(y),logits=pin(s),**masks(y),**slots))
    return out


def signal(i,a,m):
    by={}
    for j,(_,mark,match)in enumerate(CROSS):
        for n in range(4):
            for r,(op,f,t)in enumerate(DESIGN):
                key=(FAMILIES[f],mark,t,match)
                p={k:q[j][f"p{n}_{r}_2"] for k,q in m.items()}
                full=p["native"]
                first=p["mean"]
                x=p["within"]-first
                y=p["between"]-first
                assert abs(full-first-x-y)<=204
                if mark=="period":
                    assert p["within"]==p["sentence"]
                    for k in range(4):
                        arg=f"l{n}_{r}_{k}"
                        assert m["within"][j][arg]==m["sentence"][j][arg]
                sign=1 if n%2==0 else -1
                terms=dict(whole=full,average=first,within=x,between=y)
                by.setdefault(key,[]).append(dict(**{k:sign*v for k,v in terms.items()},
                        **{"abs_"+k:abs(v)for k,v in terms.items()},
                        changed=int(p["within"]*full<0),
                        helped=int(p["within"]*sign>0 and full*sign<=0),
                        hurt=int(p["within"]*sign<=0 and full*sign>0),
                        larger=int(abs(y)>abs(x)),route=int(m["native"][j][f"p{n}_{r}_0"]>=2)))
    assert len(by)==24 and all(len(l)==96 for l in by.values())
    return [dict(seed=i,arm=a,family=f,mark=p,wording=t,relation=c,n=len(b),
                 **{k:sum(r[k]for r in b)for k in b[0]})for (f,p,t,c),b in by.items()]


def gate(i,a,scores,orders,changes):
    delta=orders["within"]-orders["native"]
    sham=orders["within"]-orders["shift"]
    old=scores["native","scope"]["complete"]
    now=scores["within","scope"]["complete"]
    protected=int(all(changes[f]["unsafe"]==0 and changes[f]["lost"]<=2 for f in FAMILIES))
    absolute=int(all(scores["within",f]["complete"]>=22 and scores["within",f]["quiet_failed"]==0 and
                    scores["within",f]["go_missed"]<=2 for f in FAMILIES))
    return dict(seed=i,arm=a,before=old,after=now,additional=now-old,
             ordered=delta,sham=sham,protected=protected,absolute=absolute,
             useful=int(delta>=12 and now-old>=6 and sham>=6 and protected),
             damage=int(delta<=-12 or now-old<=-6))


def total(runs,items):
    old=list(rows("items",PANEL))
    parents={v["seed"]:v for v in rows("runs",PANEL)}
    assert len({k["seed"]for k in runs})==len(runs)>0
    assert len(items)==len(runs)*len(MODES)*len(ARMS)*24
    data={k:[]for k in ("signal","summary","mirrors","changes","gates")}
    for run in runs:
        i=run["seed"]
        assert parents[i]["exam"]==parents[i]["restored"]==run["source"]
        assert run["exam"]==run["repeat"] and run["features"]==parents[i]["swivel"]
        assert run["cov_error"]<=200000 and run["log_error"]<=2000000
        group=[v for v in items if v["seed"]==i]
        assert pin(group)==run["items"]and run["charge"]==0
        for a in ARMS:
            previous=[v for v in old if v["arm"]==a and v["seed"]==i]
            blocks={p:[v for v in group if v["arm"]==a and v["mode"]==p]for p in MODES}
            assert [{k:v for k,v in q.items()if k!="mode"}for q in blocks["native"]]==previous[72:]
            data["signal"].extend(signal(i,a,blocks))
            original=None
            scores,swapped,changes={},{},{}
            for p in MODES:
                series=blocks[p]
                _,totals,_,u,v=summary(i,a,previous[:72]+series)
                _,pairs=contrast(i,a,series,FAMILIES,CROSS,block)
                if p=="native":original=u,v
                for r in pairs:
                    if r["family"]=="scope":swapped[p]=r["switched"]
                    data["mirrors"].append(dict(**r,mode=p))
                for r in totals:
                    if r["panel"]!=PANEL:continue
                    f=r["family"]
                    scores[p,f]=r
                    data["summary"].append(dict(**r,mode=p))
                    c=compare(original,(u,v),PANEL,f)
                    data["changes"].append(dict(seed=i,arm=a,mode=p,family=f,**c))
                    if p=="within":changes[f]=c
            data["gates"].append(gate(i,a,scores,swapped,changes))
    return data


def verify():
    result=total(**{k:list(rows(k,"partition"))for k in RAW})
    for k,v in result.items():assert list(rows(k,"partition"))==v,k
    for g in result["gates"]:print("PARTITION",*g.values())


if __name__=="__main__":verify()
