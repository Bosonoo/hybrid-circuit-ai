"""WORKVOICE. Check point restoration, role exchanges and paired counts from aggregates."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
M=("off","live","first","second","sham","zero")
KEY=("seed","panel","case")


def keyed(rows,extra=()):
    f={tuple(x[k]for k in KEY+extra):x for x in rows}
    assert len(f)==len(rows)
    return f


def grade(t):
    d=keyed(t["drafts"],("mode",))
    q=keyed(t["queries"],("j",))
    roles=keyed(t["roles"],("j","property"))
    saved=keyed(t["saves"],("j",))
    items=keyed(t["items"])
    available=0
    count=0
    for z in t["runs"]:
        i=z["seed"]
        assert i in (1,2,3)
        keys=[(i,k,j)for k in ("earlier","paired")for j in range(8)]
        assert all(k in items for k in keys)
        data=defaultdict(list)
        for k in keys:
            row=items[k]
            n=row["earlier"]
            assert 1<=n<=2
            for j in range(n+row["available"]):
                if j<n:
                    assert saved[k+(j,)]["state"]
                    query=q[k+(j,)]
                    assert query["voluntary"]==query["active"]*query["possible"]
                    assert query["active"]==int(query["mode"]==1 and not query["turn"])
                    assert not query["possible"]or(query["ended"]and query["actual"]and not query["veto"])
                    if j==1:assert saved[k+(j,)]["state"]!=saved[k+(0,)]["state"]
                for name in ("job","tool","effect"):
                    p=roles[k+(j,name)]
                    assert 0<=float(p["correct"])<=1 and 0<=float(p["blank"])<=1
                    assert 1<=p["rank"]<=132 and(p["top"]==0 or p["rank"]==1)
                    assert p["pulse"]==roles[k+(j,"job")]["pulse"]
            if not row["available"]:continue
            available+=1
            assert n==2
            paired=k[1]=="paired"
            full={a:d[k+(a,)]for a in M}
            if paired:full["other"]=d[k+("other",)]
            for a,v in full.items():
                count+=1
                assert v["role"]==v["have"]*(1-v["rival"])
                assert v["opposite"]==v["rival"]*(1-v["have"])
                assert v["event"]==v["role"]*v["tool"]*v["signal"]*v["action"]*v["shape"]
                assert v["steps"] and v["rest"]==full["off"]["rest"]
                assert 0<=v["reuse"]<=v["sentences"]
                assert (v["first_change"]==-1)==(v["steps"]==full["off"]["steps"])
                assert (v["job_change"]==-1)==(v["steps"]==full["first"]["steps"])
                if a!="zero":
                    slot={"first":0,"second":1,"other":0}.get(a,2)
                    who=(i,k[1],k[2]^1)if a=="other"else k
                    assert v["pulse"]==roles[who+(slot,"job")]["pulse"]
                if a=="zero":
                    assert all(v[z]==full["off"][z]for z in ("steps","full","first","history","veto"))
                if a=="sham":assert all(value==full["live"][z]for z,value in v.items()if z!="mode")
                data[a].append(v)
            if row["submitted"]:
                assert row["open"]and row["matched"]==full["off"]["pieces"]
                assert full["off"]["ended"]==1 and not row["event"]>full["off"]["event"]
        for a,values in sorted(data.items()):
            mark=dict(seed=i,mode=a)
            t["panels"].append(dict(**mark,n=len(values),**{z:sum(v[z]for v in values)for z in (
                "role","have","rival","opposite","tool","action","signal","shape","name","same",
                "event","ended","sentences","reuse","veto")},
                changed=sum(v["first_change"]>=0 for v in values),
                immediate=sum(v["first_change"]==0 for v in values)))
        def flags(a,kind):return {k for k in keys if d.get(k+(a,),{}).get(kind,0)}
        enabled={k for k in keys if items[k]["open"]and items[k]["available"]}
        valid={k for k in keys if items[k]["job"]}
        prompt=[{k for k in keys if q.get(k+(j,),{}).get("voluntary")}for j in (0,1)]
        talk=prompt[1]
        off,live,earlier=[flags(a,"role")for a in ("off","live","first")]
        missing=(talk&enabled)-off
        now,changed=flags("live","event"),flags("first","event")
        gained=len(earlier-live)
        lost=len(live-earlier)
        moved=len(flags("other","opposite")-flags("first","opposite"))
        t["decision"].append(dict(seed=i,opened=len(enabled),asked=len(valid),correct=len(valid&off),
            early=len(prompt[0]),delayed=len(talk),available_miss=len(missing),
            repaired_live=len(missing&live),repaired_first=len(missing&earlier),
            repaired_any=len(missing&(live|earlier)),new=gained,spoiled=lost,
            given=len(live),old=len(earlier),shift=moved,used=int(moved>=3),
            gained=len(changed-now),damaged=len(now-changed),
            protect=int(gained-lost>=3 and lost<=1 and len(changed)>=len(now)),
            express=int(len(missing)>=4 and max(len(missing&live),len(missing&earlier))*2<len(missing))))
        for pos in (0,1,2):
            for prop in ("job","tool","effect"):
                entries=[roles[k+(pos,prop)] for k in keys if k+(pos,prop)in roles]
                t["read"].append(dict(seed=i,j=pos,property=prop,n=len(entries),
                    top=sum(z["top"]for z in entries),above=sum(float(z["margin"])>0 for z in entries),
                    prob_ppm=round(1e6*sum(float(z["correct"])for z in entries)/max(len(entries),1))))
    assert len(t["runs"])*16==len(items)and len(d)==count
    assert len(saved)==len(q)==sum(x["earlier"]for x in items.values())
    assert len(roles)==3*(len(q)+available)


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","items","saves","roles","queries","drafts"):t[k]=list(table("workvoice",k))
    grade(t)
    for k in ("panels","decision","read"):assert t[k]==list(table("workvoice",k)),k
    print("WORKVOICE",len(t["runs"]),t["decision"])


if __name__=="__main__":check()
