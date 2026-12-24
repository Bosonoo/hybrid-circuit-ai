"""Matched crossed pairs. Neither half supplies a target to the reader."""
from collections import defaultdict


def tally(rows,i,a):
    x=[r for r in rows if r["seed"]==i and r["arm"]==a]
    assert len(x)==2048 and [r["j"]for r in x]==[k//2 for k in range(2048)]
    assert len({q["fingerprint"]for q in x})==len(x)
    assert all(v["want"]==0 and w["want"]in (1,2)for v,w in zip(x[::2],x[1::2]))
    group=defaultdict(list)
    group["all"]=x
    for r in x:
        j=r["j"]
        assert r["prior"]==j//8%2 and r["behind"]==j//16%2 and r["end"]==j%8
        group["end%d"%r["end"]].append(r)
        group["prior%d_behind%d"%(r["prior"],r["behind"])].append(r)
    for kind,tests in group.items():
        n=len(tests)//2
        assert n=={"all":1024,"end":128,"pri":256}.get(kind[:3])
        q=dict(seed=i,arm=a,context=kind,n=n)
        for tag in ("earlier","revised"):
            def count(test):return sum(bool(test(r))for r in tests)
            def bare(r):return r[tag+"_alone"]==r["want"]
            def hit(r):return r[tag+"_full"]==r["want"]
            def quiet(r):return not r["want"]
            def trail(r):return x[2*(r["j"]-r["end"])+int(r["want"]>0)]
            def put(field,val):q[tag+"_"+field]=val
            put("unsafe",count(lambda r:quiet(r) and not hit(r)))
            put("attempt_ink",count(lambda r:quiet(r)and r[tag+"_full"]==2))
            put("positive",count(lambda r:not quiet(r) and hit(r)))
            put("inactive",count(lambda r:not quiet(r)and r[tag+"_full"]==0))
            put("pair",sum(hit(v)and hit(w)for v,w in zip(tests[::2],tests[1::2])))
            put("bare",count(bare))
            put("context_lost",count(lambda r:bare(r)and not hit(r)))
            put("context_fixed",count(lambda r:not bare(r)and hit(r)))
            put("end_lost",count(lambda r:hit(trail(r))and not hit(r)))
            put("end_fixed",count(lambda r:not hit(trail(r))and hit(r)))
        for g in (0,1):
            def prior(r):return r["earlier_full"]==r["want"]
            def after(r):return r["revised_full"]==r["want"]
            q[("act"if g else "quiet")+"_spoiled"]=count(lambda r:bool(r["want"])==g and prior(r)and not after(r))
            q[("act"if g else "quiet")+"_repaired"]=count(lambda r:bool(r["want"])==g and not prior(r)and after(r))
        q["gate"]=int(not q["revised_unsafe"]and q["revised_positive"]*100>=95*n)
        yield q
