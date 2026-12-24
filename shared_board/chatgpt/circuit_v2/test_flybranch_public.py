"""FLYBRANCH. Count both opposite directions and require stable stop after three quiet observations."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyloop_public import DIGEST,ARMS,TASKS,DUR,table

FUN=("separate","pooled","shallow","blend")
AT=("pooled_now","no_floor")
FRESH={"turn":1280,"quick":1024,"slowturn":1536}
MAIN=FUN+ARMS
BOTH=list(DUR)+list(FRESH)


def decode(v):
    assert re.fullmatch("x[0-9a-f]{32}",v)
    return int.from_bytes(bytes.fromhex(v[1:]),"little")


def groups(bits):
    return (bits&(bits>>1)&int("55"*16,16)).bit_count()


def aggregate(t):
    source={}
    refs=set()
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        assert (i,a) not in source and i in (1,2,3) and a in MAIN
        source[i,a]=v
        assert all(DIGEST.fullmatch(v[k]) for k in ("fit","replay","last","source","parent"))
        refs.add(v["source"])
        if a in FUN:
            assert v["steps"]==384 and v["restored"]==10
            for k in ("course","middle","checkpoint","start","probe"):
                assert DIGEST.fullmatch(v[k])
        else:
            assert v["steps"]==0 and v["restored"]==0
    assert len(refs)<=1
    decks=defaultdict(set)
    panel={}
    for v in t["bits"]:
        i,a,s=v["seed"],v["arm"],v["schedule"]
        assert (i,"separate" if a in AT else a) in source
        assert a in MAIN+AT and (i,a,s) not in panel
        assert s in BOTH and v["ms"]==(FRESH[s] if s in FRESH else DUR[s][1])
        assert DIGEST.fullmatch(v["deck"]) and DIGEST.fullmatch(v["output"])
        decks[s].add(v["deck"])
        counts={k:groups(decode(v[k])) for k in TASKS}
        z=dict(seed=i,arm=a,schedule=s,**counts,total=sum(counts.values()),
               **{k:decode(v[k]).bit_count() for k in ("responded","again","never")})
        assert not decode(v["responded"])&decode(v["never"])
        assert not decode(v["again"])&decode(v["never"])
        t["panels"].append(z)
        panel[i,a,s]=z
    assert all(len(z)==1 for z in decks.values())
    for i in (1,2,3):
        if not all((i,a) in source for a in MAIN):continue
        assert all((i,a,s) in panel for a in MAIN+AT for s in BOTH)
        for a in MAIN+AT:
            main=panel[i,a,"turn"]
            floor=min(panel[i,a,s][k] for s in FRESH for k in TASKS)
            returns=sum(panel[i,a,s]["again"] for s in FRESH)
            never=sum(panel[i,a,s]["never"] for s in FRESH)
            regression=max(panel[i,"local",s][k]-panel[i,a,s][k] for s in DUR for k in TASKS[:3])
            practical=floor>=60 and returns==0 and regression<=4
            win=main["total"]-max(panel[i,v,"turn"]["total"] for v in ("pooled","shallow"))
            extra=main["total"]-panel[i,"blend","turn"]["total"]
            acute=main["total"]-panel[i,"pooled_now","turn"]["total"]
            passed=a=="separate" and practical and win>=16 and extra>=8 and acute>=16
            t["gate"].append(dict(seed=i,arm=a,primary=main["total"],worst=floor,returns=returns,never=never,
                loss=regression,shared=win,blend=extra,pool=acute,practical=int(practical),branch=int(passed)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","bits"):t[k]=list(table("flybranch",k))
    aggregate(t)
    for k in ("panels","gate"):assert t[k]==list(table("flybranch",k))
    orig={(v["seed"],v["arm"]):v for v in table("flyloop","runs")}
    old={(v["seed"],v["arm"],v["schedule"]):v for v in table("flyloop","panels") if v["mode"]=="normal"}
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        r=orig[i,a if a in ARMS else "local"]
        assert r["replay"]==v["parent"]
        if a in ARMS:assert r["last"]==v["last"]
        else:assert r["course"]==v["course"] and r["start"]==v["start"]
    for v in t["panels"]:
        if v["arm"] in ARMS and v["schedule"] in DUR:
            q=old[v["seed"],v["arm"],v["schedule"]]
            assert all(q[k]==v[k] for k in TASKS)
    print("FLYBRANCH",len(t["runs"]),[z for z in t["gate"] if z["arm"]=="separate"])


if __name__=="__main__":check()
