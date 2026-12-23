"""SUMTABLE. Anonymous scoring and paired contrast on the original interrupt."""
from sumtable_cases import cards
from itertools import product
from collections import Counter


def examine(t,seed,arm,reference):
    r=[v for v in t["answers"] if v["seed"]==seed and v["arm"]==arm]
    docs=cards()
    assert len(r)==216 and len({z["input"]for z in r})==216
    count={}
    copies=Counter()
    for z,(f,x,y,g,q)in zip(r,docs,strict=True):
        assert [z[k]for k in ("frame","x","y","group")]==[f,x,y,g]
        assert z["pair"]>=z["count"]>=0 and (z["pair"]>0)==(g=="seen")
        assert (z["total"]==0)==(g=="missing") and z["total"]>=z["pair"]
        assert z["ended"]in (0,1)and z["word"]==int(z["ended"]and z["number"]==x+y)
        assert z["mention"]>=max(z["word"],z["digit"])and not z["word"]*z["digit"]
        assert z["number"]in range(-1,13)
        assert 0<=z["size"]<=12 and (z["ended"]or z["size"]==12)
        if f==0:
            count[x,y]=z["pair"]
            copies[x+y]+=z["pair"]
        else:assert count[x,y]==z["pair"]
        if f>=3:assert z["count"]==0
    assert all(z["total"]==copies[z["x"]+z["y"]]for z in r)
    same=dict(seed=seed,arm=arm)
    for frame,group in product(range(6),("seen","held","missing")):
        part=[z for z in r if z["frame"]==frame and z["group"]==group]
        assert len(part)=={"seen":27,"held":7,"missing":2}[group]
        tally={k:sum(z[k]for z in part)for k in ("word","digit","mention","ended","blank")}
        t["forms"].append(dict(**same,frame=frame,group=group,n=len(part),
                               practised=sum(z["count"]>0 for z in part),**tally))
    stable=seen=0
    pair={ (z["x"],z["y"],z["frame"]):z for z in r }
    for (x,y),n in count.items():
        six=[pair[x,y,k]for k in range(6)]
        good=sum(z["word"]for z in six)
        known=six[0]["group"]
        stable+=int(known=="held"and good==6)
        if known=="seen":seen+=good
        t["pairs"].append(dict(**same,x=x,y=y,group=known,practice=n,
             familiar=sum(z["word"]for z in six[:3]),novel=sum(z["word"]for z in six[3:]),
             good=good,whole=int(good==6),different=len({z["reply"]for z in six})))
    for answer in (4,5,6):
        a=[z for z in r if z["x"]+z["y"]==answer]
        old=[z for z in a if z["group"]=="seen"]
        new=[z for z in a if z["group"]=="held"]
        assert old and new and len(old)+len(new)==len(a)
        t["matched"].append(dict(**same,answer=answer,practice=copies[answer],
            familiar=len(old),inside=sum(z["word"]for z in old),
            holdout=len(new),outside=sum(z["word"]for z in new)))
    anchor=pair[2,3,3]["word"]
    former=[z for z in reference if z["seed"]==seed and z["arm"]==arm]
    assert len(former)==128 and all(z["aside"]in (0,1)for z in former)
    given=sum(z["aside"]for z in former)
    outside=sum(z["word"] for z in r if z["group"]=="held")
    t["decision"].append(dict(**same,inside=seen,outside=outside,complete=stable,
          unseen=sum(z["word"]for z in r if z["group"]=="missing"),
          before=anchor,later=given,lost=anchor*(128-given),gained=(1-anchor)*given,
          ready=int(stable==7 and 100*seen>=95*162 and anchor and 100*(128-given)<=2*128)))
