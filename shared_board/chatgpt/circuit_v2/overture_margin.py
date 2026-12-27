"""OVERTURE. Public recount. The two-way comparisons repeat the same free answers."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from firstbar_cases import deck,pin,ARMS,PAIRS,BRANCH
from loom_counts import rows,buckets
from firstbar_shift import separate

GROUPS=("cue","fresh","change")
LEVEL=("raw","final")
VIEWS=("own","blank","swap")


def totals(runs,items):
    earlier=buckets(rows("runs","overture"),"seed","arm")
    free=buckets(rows("items","overture"),"seed","arm","j","branch")
    records=buckets(items,"seed","arm")
    starts=sorted({q["seed"]for q in runs})
    assert len({q["program"]for q in runs})==1 and len({q["deck"]for q in runs})==1
    assert len(runs)==2*len(starts)==len(records)
    tests=[]
    decision=[]
    paired=[]
    for run in runs:
        i,a=run["seed"],run["arm"]
        old,=earlier[i,a]
        data=records[i,a]
        assert pin(data)==run["items"]and len(data)==2016
        assert run["prior"]==old["exam"]and all(run[k]==old[k]for k in ("model","events"))
        matched=buckets(data,"j","pair","level","method")
        assert len(matched)==1008
        for level in LEVEL:
            totals={}
            for group,n in zip(GROUPS,(72,72,24),strict=True):
                codes=[(j,h)for j in range(24)for h in range(7)if GROUPS[h//3]==group]
                assert len(codes)==n
                entries=[]
                signals=[]
                for j,h in codes:
                    q=deck()[j][2]
                    tag=dict(seed=i,arm=a,level=level,group=group,j=j,pair=h)
                    summary={}
                    for view in VIEWS:
                        x,y=z=matched[j,h,level,view]
                        assert (x["side"],y["side"])==(0,1)
                        assert x["yes"]==y["no"]
                        assert y["yes"]==x["no"]and x["yes"]!=x["no"]
                        assert all(x[k]==y[k]for k in ("lead","case","given","internal"))
                        assert x["given"]==matched[j,h,"final","own"][0]["given"]
                        ok=[]
                        for v,k in zip(z,PAIRS[h],strict=True):
                            assert v["group"]==group and v["branch"]==BRANCH[k]
                            assert v["margin"]==1000 or v["win"]==int(v["margin"]>1000)
                            assert v["margin"]==-1000 or v["loss"]==int(v["margin"]< -1000)
                            assert v["rank"]>=1 and v["behind"]>=0 and 20<=v["lead"]<=30
                            assert not v["sole"]or v["best"]==v["yes"]
                            original,=free[i,a,j,BRANCH[k]]
                            assert original["cue"]==pin(q[k][0])and original["target"]==q[k][1]
                            ok.append(original["whole"])
                        summary[view]=x["win"]*y["win"]
                        if view=="swap":summary["follows"]=x["loss"]*y["loss"]
                        if view=="own":
                            summary.update(top=x["sole"]*y["sole"],free=ok[0]*ok[1],identical=int(x["distribution"]==y["distribution"]),
                                           twice_mean=x["margin"]+y["margin"],trace=x["internal"],lead=x["lead"])
                            signals.extend(z)
                    trial=dict(**tag,**summary)
                    entries.append(trial)
                    paired.append(trial)
                t={k:sum(r[k]for r in entries)for k in ("own","swap","follows","blank","top","free","identical")}
                for p,k in (("repaired","blank"),("spoiled","blank"),("donor","follows")):
                    t[p]=sum(int(q["own"]and (q[k]if p=="donor"else not q[k]))if p!="spoiled"
                             else int(q[k]and not q["own"])for q in entries)
                gap=round(median(r["twice_mean"]for r in entries)/2)
                strong=sum(int(u["win"])for u in signals)
                t.update(n=n,gap=gap,win=strong,first=sum(u["sole"]for u in signals),
                       ties=sum(1-u["win"]-u["loss"]for u in signals),
                       right_not_said=sum(u["own"]and not u["free"]for u in entries),
                       wrong_first=sum(u["win"]and not u["sole"]for u in signals),
                       med_rank=round(median(r["rank"]for r in signals)*2),
                       **{k:round(sum(u[k]for u in signals)/len(signals))for k in ("halt","nats","entropy","behind")})
                assert t["own"]-t["blank"]==t["repaired"]-t["spoiled"]
                totals[group]=t
                tests.append(dict(seed=i,arm=a,level=level,group=group,**t))
            x,y,z=[totals[k]for k in GROUPS]
            signal=min(x["own"],y["own"])>=48 and z["own"]>=16
            drive=z["donor"]>=12 and z["own"]-z["blank"]>=6
            decision.append(dict(seed=i,arm=a,level=level,cue=x["own"],fresh=y["own"],change=z["own"],
               swap=z["donor"],gain=z["own"]-z["blank"],oriented=int(signal),returns=int(signal and drive)))
    return dict(summary=tests,pairs=paired,decision=decision,shift=separate(items,paired))


def verify():
    exports=totals(list(rows("runs","overtureprobe")),list(rows("items","overtureprobe")))
    for k,v in exports.items():assert v==list(rows(k,"overtureprobe")),k
    for r in exports["decision"]:
        if r["level"]=="final":print("OVERTURE matched prefix",r)
    return exports


if __name__=="__main__":verify()
