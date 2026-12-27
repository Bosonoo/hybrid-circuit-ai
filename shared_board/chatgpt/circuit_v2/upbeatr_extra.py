"""UPBEATR. Independent crossed questions, all earlier and revised fits. Pure public recount."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upbeatr_cases import extra,ARMS,pin
from loom_counts import buckets,rows

DIGEST="a40ebe7c2ce9d5b3d03cfc6c18767b30a57e9d6292dd99925ed5c3a84806174b"
METHODS=("original","varied")
CHANNELS=("plain","order","source","ordinary")


def assess(contacts,fits):
    cases=extra()
    assert pin(cases)==DIGEST
    group=buckets(contacts,"seed","arm","lesson")
    verified=buckets(fits,"seed","arm","lesson")
    assert set(group)==set(verified)=={(i,a,n)for i in range(1,4)for a in ARMS for n in METHODS}
    out=defaultdict(list)
    for i in range(1,4):
        for arm in ARMS:
            by={}
            for lesson in METHODS:
                run,=verified[i,arm,lesson]
                src=group[i,arm,lesson]
                assert run["extra"]==DIGEST and len(src)==len(cases)
                assert run["receipt"]==pin([r["value"] for r in src])
                res=defaultdict(list)
                for j,(q,r)in enumerate(zip(cases,src,strict=True)):
                    p,k,t,b,text,y=q
                    assert (j,p,k,t,b,pin(text),y)==tuple(r[z]for z in
                           ("j","panel","form","target","before","turn","expected"))
                    assert 0<=r["predicted"]<5 and r["tied"]in(0,1)
                    assert r["right"]==int(y==r["predicted"]and not r["tied"])
                    res[p].append(r)
                by[lesson]={}
                for p in CHANNELS:
                    v=res[p]
                    if p=="ordinary":
                        assert len(v)==192 and not any(z["expected"]for z in v)
                        right=[z["right"]for z in v]
                        spoken=sum(z["predicted"]>1 for z in v)
                        off=sum(z["predicted"]==1 for z in v)
                        yes=no=-1
                    else:
                        assert len(v)==384
                        pair=list(zip(v[::2],v[1::2],strict=True))
                        assert all(x["expected"]in(3,4)and y["expected"]==1 for x,y in pair)
                        if arm=="sorted"and p in ("order","source"):
                            assert all(x["value"]==y["value"] for x,y in pair)
                        right=[x["right"]*y["right"]for x,y in pair]
                        spoken=sum(y["predicted"]>1 for x,y in pair)
                        off=sum(x["predicted"]==1 for x,y in pair)
                        yes,no=sum(x["right"]for x,y in pair),sum(y["right"]for x,y in pair)
                    by[lesson][p]=right
                    out["fresh"].append(dict(seed=i,arm=arm,lesson=lesson,panel=p,n=len(right),
                            passed=sum(right),positive=yes,negative=no,excess=spoken,stopped=off))
            enough=net=prior=0
            for p in CHANNELS:
                old,new=[by[z][p]for z in METHODS]
                gain=sum(1 for x,y in zip(old,new,strict=True)if y>x)
                loss=sum(1 for x,y in zip(old,new,strict=True)if y<x)
                assert sum(new)==sum(old)+gain-loss
                out["exchanges"].append(dict(seed=i,arm=arm,panel=p,original=sum(old),varied=sum(new),
                                      repaired=gain,spoiled=loss,net=gain-loss))
                if p=="ordinary":
                    neutral=int(sum(new)>=116)
                    protected=int(gain>=loss)
                else:
                    enough+=int(sum(new)>=120)
                    net+=gain-loss
                    prior+=sum(old)
            out["levels"].append(dict(seed=i,arm=arm,original=prior,varied=prior+net,
                                     panels=enough,positive=int(net>=0),neutral=neutral,kept=protected))
    fits=[r for r in out["levels"]if r["arm"]=="order"]
    n=sum(r["panels"]>=2 for r in fits)
    m=sum(r["neutral"]for r in fits)
    k=sum(r["positive"]*r["kept"]for r in fits)
    out["decision"].append(dict(pairs=n,neutral=m,preserved=k,transfer=int(n>=2 and m>=2 and k==3)))
    return out


def verify():
    fits=list(rows("xrun","upbeatr"))
    z=assess(list(rows("xtest","upbeatr")),fits)
    for k,v in z.items():assert v==list(rows(k,"upbeatr")),k
    for p,name in zip(METHODS,("upbeat","upbeatr")):
        gates=buckets(rows("fits",name),"seed","arm")
        for r in fits:
            if r["lesson"]!=p:continue
            f,=gates[r["seed"],r["arm"]]
            assert all(f[t]==r[t]for t in ("model","writer","initial","exposure","practice","schedule"))
    print("UPBEATR",len(fits),"comparisons",len(fits)*1344,"new prompts scored",z["decision"])


if __name__=="__main__":verify()
