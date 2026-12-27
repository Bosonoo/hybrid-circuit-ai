"""Recount geometry-based choices and timing from anonymous station codes."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import grover_cases as c

ARMS=c.MODES+("last","letters","body","gru_body")
SAVES=(0,*c.SAVES)
RAW=("attempts","repeats","measures")
DERIVED=("grades","fits","decision")


def count(text):
    code=text.replace(".","")
    assert c.code([c.SYMBOLS.index(k)for k in code])==text
    assert len(code)==115
    return sum(v==c.SYMBOLS[y] for v,(_,_,y)in zip(code,c.deck()[1],strict=True))


def check(t):
    def key(v):return v["seed"],v["arm"]
    orig,series,first={},{},{}
    for name in ("grover","forkline"):
        for z in table(name,"fits"):orig[key(z)]=z
        for z in table(name,"series"):
            if z["step"]in SAVES:series[key(z),z["step"]]=z
        for z in table(name,"results"):first[key(z)]=z["arrival"]
    assert len(t["attempts"])==len(set(map(key,t["attempts"])))
    expected={key(u)for u in t["attempts"]if u["confirmed"]}
    assert len(t["repeats"])==len(expected)and len(t["measures"])==len(SAVES)*len(expected)
    totals=defaultdict(list)
    for z in t["repeats"]:
        i,a=k=key(z)
        assert i in (1,2,3)and a in ARMS and k in expected
        expected.remove(k)
        assert orig[k]["trial"]==z["fit"]and orig[k]["again"]==z["check"]
        assert c.seal(c.deck())==z["deck"]and len(z["code"])==len(z["order"])==64
        seen=[v for v in t["measures"]if key(v)==k]
        assert tuple(v["step"]for v in seen)==SAVES
        before=count(seen[0]["true"])
        if a in ("last","body","gru_body"):
            assert all(all(v[j]==seen[0][j]for j in ("embedding","true","scrambled","station","service"))for v in seen)
        entries=[]
        for v in seen:
            step=v["step"]
            prior=series[k,step]
            assert v["model"]==prior["model"]and prior["monitor"]==v["monitor"]
            for sym in ("station","service"):
                assert 0<=v[sym]<=1000000
                assert 0<=v[sym+"_null"]<=v[sym+"_max"]<=1000000
            call=count(v["true"])
            sham=count(v["scrambled"])
            positive=int(v["station"]-v["station_null"]>=200000 and call>=92 and call-max(sham,before)>=46)
            entries.append(dict(seed=i,arm=a,step=step,choices=call,control=sham,real=v["monitor"],
                              match=positive,off=call-v["monitor"]))
        t["grades"].extend(entries)
        full=entries[-1]["match"]
        when=first[k]
        found=next((p["step"]for p,q in zip(entries,entries[1:])if p["match"]and q["match"]and
                    p["step"]+1000<=when and p["real"]<=57 and q["step"]<when),-1)
        last=entries[-1]
        raw=seen[-1]
        mark=dict(seed=i,arm=a,initial=before,right=last["choices"],control=last["control"],
            actual=last["real"],final=full,arrival=when,leading=found,early=int(full and found>=0),
            station=raw["station"],null=raw["station_null"],service=raw["service"])
        t["fits"].append(mark)
        totals[a].append(mark)
    assert not expected
    for a,items in sorted(totals.items()):
        final=sum(v["final"]for v in items)
        lead=sum(v["early"]for v in items)
        t["decision"].append(dict(arm=a,n=len(items),passed=final,led=lead,all_three=int(final==3),timing=int(lead==3)))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in RAW:t[k]=list(table("spokes",k))
    check(t)
    assert t["fits"]
    for k in DERIVED:assert list(table("spokes",k))==t[k],k
    print("SPOKES",len(t["fits"]),t["decision"])
