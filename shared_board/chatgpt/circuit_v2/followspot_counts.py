"""Recount FOLLOWSPOT from the public tables. Integer margins are scaled by 1e8."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets

MODES=("native","uniform","select","equal","donor","label","other")
SIZES={"cue":72,"fresh":72,"change":24}


def total(runs,items):
    tests=buckets(items,"seed","level","group","method")
    assert runs and len({r["scripts"]for r in runs})==len({r["deck"]for r in runs})==1
    assert len({r["seed"]for r in runs})==len(runs)and len(items)==4704*len(runs)
    summary=[];gate=[]
    for r in runs:
        i=r["seed"]
        for level in ("final","raw"):
            results={}
            for group,n in SIZES.items():
                def ordered(m):
                    return sorted(tests[i,level,group,m],key=lambda x:(x["j"],x["pair"],x["side"]))
                def score(a):
                    return [x["win"]for x in a]
                def free(a):
                    return [int(x["rank"]==1 and x["sole"])for x in a]
                def both(a):
                    return [int(l and r)for l,r in zip(a[::2],a[1::2],strict=True)]
                prior=ordered("native")
                base=score(prior)
                pair=both(base)
                assert len(prior)==2*n and len({v["case"]for v in prior})==n
                select=ordered("select")
                label=ordered("label")
                for method in MODES:
                    p=ordered(method)
                    assert len(p)==n*2
                    for j,(x,y)in enumerate(zip(prior,p)):
                        assert all(x[k]==y[k]for k in ("j","case","side","pair","given","yes","no","branch"))
                        assert y["side"]==j%2 and y["yes"]==p[j^1]["no"]and y["case"]==p[j^1]["case"]
                        assert y["yes"]!=y["no"]and 1<=y["rank"]<=4096
                        if method=="native":assert y["delta"]==0
                        if method=="uniform":assert y["delta"]<=2000
                        if method=="donor":assert y["current"]==select[j^1]["current"]
                        if method=="other":assert y["current"]==label[j^1]["current"]
                        if method=="equal"and select[j]["size"]>0:assert abs(y["size"]-x["size"])<=5000
                        assert y["win"]+y["loss"]<=1
                    v=score(p)
                    w=both(v)
                    u=free(p)
                    z=free(prior)
                    gain=lambda a,b:sum(s>t for s,t in zip(a,b,strict=True))
                    results[group,method]=sum(w)
                    summary.append(dict(seed=i,level=level,group=group,method=method,n=n,one=sum(v),
                        up=gain(v,base),down=gain(base,v),pairs=sum(w),repair=gain(w,pair),spoil=gain(pair,w),
                        top=sum(u),better=gain(u,z),worse=gain(z,u),both_top=sum(both(u)),
                        same=sum(a["best"]==b["best"]for a,b in zip(prior,p)),
                        margin=round(median(q["margin"]for q in p)),
                        shift=round(median(b["margin"]-a["margin"]for a,b in zip(prior,p))),
                        rank=round(median(q["rank"]for q in p)),nats=round(sum(q["nats"]for q in p)/len(p)),
                        size=round(median(q["size"]for q in p)),delta=max(q["delta"]for q in p)))
            def diff(k,m,o="native"):return results[k,m]-results[k,o]
            for m,c in (("select","donor"),("label","other")):
                g=diff("change",m)
                donor=diff("change",m,c)
                a,b=(diff(k,m)for k in ("cue","fresh"))
                gate.append(dict(seed=i,level=level,method=m,change=results["change",m],
                      gain=g,contrast=donor,cue=a,fresh=b,
                      screen=int(min(g,donor)>=6 and(m=="label"or min(a,b)>=-2))))
    return dict(summary=summary,gate=gate)


def verify():
    results=total(*(list(rows(k,"followspot"))for k in ("runs","items")))
    for name,table in results.items():assert table==list(rows(name,"followspot"))
    for v in results["gate"]:
        if v["level"]=="final":print("FOLLOWSPOT",*v.values())
    return results


if __name__=="__main__":verify()
