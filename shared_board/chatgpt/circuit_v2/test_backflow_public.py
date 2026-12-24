"""Auditable signed margins in millionths. Interventions and traces stay separate."""
from pathlib import Path
from collections import defaultdict
import math,sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def summarize(t):
    kernel=[[float(r["u"+str(k)])for k in range(4)]for r in t["kernel"]]
    assert [r["marks"]for r in t["kernel"]]==list(range(33))
    u=[1.,0.,0.,0.]
    for c in kernel:
        assert all(abs(y-x)<1e-12 for x,y in zip(u,c,strict=True))
        # Propagate the readout backwards one event, independent of the writer.
        a,b,d,e=u
        u=[a*7/8+b/16,a/8+b*29/32+d/64,b/32+d*125/128+e/256,d/128+e*509/512]
    by=defaultdict(dict)
    fits={(row["seed"],row["model"])for row in t["checks"]}
    assert len(fits)==len(t["checks"])
    for row in t["histories"]:
        key=(row["seed"],row["model"],row["branch"])
        assert key[:2]in fits and row["j"]not in by[key]
        assert abs(row["before"]-row["a0"])<=11
        for k,v in enumerate(kernel[8]):
            assert abs(row["a"+str(k)]*v-row["z"+str(k)])<=1.01
        assert row["rest"]+sum(row["z"+str(k)]for k in range(4))==row["after"]
        by[key][row["j"]]=row
    means={}
    for key,records in sorted(by.items()):
        seed,model,mode=key
        assert set(records)==set(range(256))
        tag=dict(seed=seed,model=model,branch=mode)
        pairs=[(records[j],records[j+1])for j in range(0,256,2)]
        valid=[h for h in pairs if all(x["eligible"]for x in h)]
        same=[h for h in valid if all(x["erase_eligible"]==1 for x in h)]
        assert valid
        def average(func,pool=valid):
            return round(sum(func(x) for h in pool for x in h)/(2*len(pool))) if pool else 0
        def count(predicate,pool=valid):
            return sum(all(predicate(x)for x in h)for h in pool)
        def direct(x,k):
            return sum(v*x["a"+str(j)] for j,v in enumerate(kernel[k]))
        def slow(x):return x["z1"]+x["z2"]+x["z3"]
        def adjusted(x):return x["after"]-slow(x)
        curve=[]
        for k in range(33):
            a=average(lambda x:direct(x,k))
            curve.append(a)
            t["decay"].append(dict(**tag,k=k,eligible=len(valid),margin=a,
                both=count(lambda x:direct(x,k)>.5),opposite=count(lambda x:direct(x,k)<-.5)))
        v=dict(**tag,eligible=len(valid),same=len(same),observed=count(lambda x:x["actual"],pairs),
               initial=count(lambda x:x["initial"],pairs),erase=count(lambda x:x["cleared"]==1,pairs)if same else -1,
               mean_before=curve[0],direct=curve[8],slow=average(slow),fast=average(lambda x:x["z0"]),
               later=average(lambda x:x["rest"]),mean_after=average(lambda x:x["after"]),
               cross=next((j for j,k in enumerate(curve)if k<0),-1),
               matched=count(lambda x:x["after"]>0,same),removed=count(lambda x:adjusted(x)>0,same),
               erased=count(lambda x:x["erase"]>0,same),direct_gap=average(slow,same),
               actual_gap=average(lambda x:x["after"]-x["erase"],same),
               deviation=average(lambda x:abs(adjusted(x)-x["erase"]),same),
               gain=count(lambda x:x["after"]>0,same)-count(lambda x:x["erase"]>0,same))
        t["panels"].append(v)
        means[key]=v
    for i,a in sorted(fits):
        once,keep,change=[means[i,a,k]for k in ("once","retain","revise")]
        assert once["slow"]==0 and once["same"]==0
        t["decision"].append(dict(seed=i,model=a,keep=keep["slow"],change=change["slow"],
            crossing=change["cross"],reversed=int(change["mean_before"]>0 and 0<change["cross"]<=16),
            signed=int(keep["slow"]>0 and change["slow"]<0),net=change["observed"]-change["erase"]))


def check():
    assert not sys.flags.optimize
    read=lambda s:list(table("backflow",s))
    data=defaultdict(list)
    for k in ("kernel","histories","checks"):data[k]=read(k)
    summarize(data)
    assert data["checks"]
    refs={(r["seed"],r["model"]):r for r in table("estuary","runs") if r["rule"]=="chain"}
    totals={(r["seed"],r["model"],r["trial"]):r["ok"]for r in table("estuary","panels") if r["rule"]=="chain"}
    for v in data["checks"]:
        q=refs[v["seed"],v["model"]]
        for a,b in zip(("exam","replay","parameters","deck","origin"),("exam","replay","net","deck","parent")):
            assert v[a]==q[b] and re.fullmatch("[0-9a-f]{64}",v[a])
        assert 0<=float(v["check"])<1e-5
    for v in data["panels"]:
        for suf,stat in (("_8","observed"),("_0","initial"),("zero","erase")):
            if v[stat]!=-1:assert v[stat]==totals[v["seed"],v["model"],v["branch"]+suf]
    for k in ("panels","decay","decision"):assert data[k]==read(k),k
    print("BACKFLOW",len(data["checks"]),len(data["histories"]),"checks ok")


if __name__=="__main__":check()
