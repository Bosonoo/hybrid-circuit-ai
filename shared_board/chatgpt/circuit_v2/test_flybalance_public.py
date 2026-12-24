"""Recount FLYBALANCE classifications and matched repairs from the public tables."""
from pathlib import Path
from collections import defaultdict
import sys
import math
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flymap_public import answer,table,MEASURES,ALL

PANELS=("short","long","double")
NEW=("balance","weights","inputs")
RAW=("events","attempts","fits","steps","outputs","wiring")


def assess(t):
    prior={(r["seed"],r["arm"]):r for r in table("flymap","fits")}
    known={tuple(map(int,r["changes"][1:].split("_")))[-3:]for r in table("flymap","events")}
    ev=defaultdict(list)
    for r in t["events"]:
        a=ev[r["panel"]]
        assert r["j"]==len(a)
        a.append(tuple(map(int,r["changes"][1:].split("_"))))
    expected={}
    for n,l in zip(PANELS,(3,24,48),strict=True):
        deck=ev[n]
        assert len(set(deck))==len(deck)==256
        assert all(len(x)==l and all(0<=j<30 for j in x)for x in deck)
        assert [x[-3:]for x in deck]==ev["short"] and not known.intersection(ev["short"])
        assert [x[-24:]for x in ev["double"]]==ev["long"]
        for u,v in zip(deck[::2],deck[1::2],strict=True):
            assert u[:-3]==v[:-3]and sorted(u[-3:])==sorted(v[-3:])
            assert sum(answer(j,u)!=answer(j,v)for j in range(6))==3
        expected[n]=[answer(j,x)for x in deck for j in range(6)]
    key=lambda x:(x["seed"],x["arm"])
    pending={}
    for r in t["attempts"]:
        i,a=z=key(r)
        assert z not in pending and a in ALL+NEW and 1<=i<=3
        base=prior[i,"measured"if a in NEW else a]
        assert r["source"]==base["repeat"]and float(r["seconds"])>=float(r["training"])>=0
        pending[z]=r
    fits={}
    for r in t["fits"]:
        i,a=z=key(r)
        assert pending[z]["replayed"]==1 and pending[z]["fit"]==r["fit"]
        assert (r["n"],r["width"])==MEASURES.get(a,(346,49))[:2]
        assert r["course"]==prior[i,"measured"]["course"] and z not in fits
        for k in ("fit","again","first","last","course","scripts"):
            assert re.fullmatch("[0-9a-f]{64}",r[k])
        if a in ALL:assert r["last"]==prior[z]["last"]
        fits[z]=r
    assert {z for z,r in pending.items()if r["replayed"]}==set(fits)
    steps=defaultdict(list)
    observed={}
    for r in t["steps"]:
        z=key(r)
        assert z in fits and z[1]in NEW
        assert math.isfinite(float(r["loss"]))and math.isfinite(float(r["norm"]))
        steps[z].append(r["step"])
        assert observed.setdefault((z[0],r["step"]),r["data"])==r["data"]
        if r["step"]==512:assert r["end"]==fits[z]["last"]
    for z in fits:
        if z[1]in NEW:assert steps[z]==list(range(1,513))
    moved={}
    for r in t["wiring"]:
        i,a=z=key(r)
        d=r["direction"]
        assert z in fits and a in NEW and d in (0,1)and (i,a,d)not in moved
        assert (r["n"],r["edges"])==[(7225,140),(7627,132)][d]
        assert not r["send_degree"] and not r["receive_degree"]and not r["incoming"]
        if a!="inputs":assert not r["outgoing"]
        else:assert not r["distribution"]
        assert math.isclose(float(r["lost"]),r["moved"]/r["n"])and r["moved"]>=r["off_support"]
        if a=="weights":
            assert r["overlap"]==r["edges"]and r["off_support"]==0
            ok=float(r["lost"])>=.15
        else:
            ok=(r["off_support"]>=.15*r["n"] and r["edges"]-r["overlap"]>=.15*r["edges"])
        moved[i,a,d]=ok
    predictions={}
    stimulus={}
    for r in t["outputs"]:
        i,a=z=key(r)
        n=r["panel"]
        assert z in fits and n in PANELS and (i,a,n)not in predictions
        assert stimulus.setdefault(n,(r["input"],r["goal"]))==(r["input"],r["goal"])
        assert len(r["answers"])==1536 and set(r["answers"])<=set("abcdefx")
        vals=["abcdef".find(x)==goal for x,goal in zip(r["answers"],expected[n],strict=True)]
        predictions[i,a,n]=(vals,[all(vals[j:j+12])for j in range(0,1536,12)])
    assert len(predictions)==len(fits)*3
    for i in (1,2,3):
        if not all((i,a)in fits for a in ALL+NEW):continue
        results={}
        for a in ALL+NEW:
            for n in PANELS:
                yes=predictions[i,"measured",n][1]
                raw,test=predictions[i,a,n]
                gains=sum(v and not u for v,u in zip(yes,test))
                losses=sum(u and not v for v,u in zip(yes,test))
                assert gains-losses==sum(yes)-sum(test)
                t["panels"].append(dict(seed=i,arm=a,panel=n,answers=sum(raw),total=len(raw),
                    complete=sum(test),groups=len(test),repairs=gains,spoils=losses))
                results[a,n]=sum(test)
        first=lambda n:results["measured",n]
        gap=lambda arms:min(first(n)-results[a,n]for a in arms for n in PANELS[1:])
        strong=all(moved[i,a,d]for a in ("balance","inputs")for d in (0,1))
        variation=all(moved[i,"weights",d]for d in (0,1))
        sham=max(abs(first(n)-results["sham",n])for n in PANELS)
        layout=gap(["balance","inputs","readdress","return"])
        degree=gap(["weights"])
        plain=gap(["local","islands","tied","gru49"])
        held=min(first(n)for n in PANELS[1:])
        drift=first("short")-results["local","short"]
        t["decision"].append(dict(seed=i,shift=int(strong),magnitude=int(variation),
              short=first("short"),long=first("long"),double=first("double"),
              sham=sham,margin=layout,count_gap=degree,simple_gap=plain,short_gap=drift,
              topology=int(strong and sham<=2 and layout>=12),value=int(variation and degree>=12),
              engineering=int(held>=96 and plain>=12 and drift>=-2)))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for tag in RAW:t[tag]=list(table("flybalance",tag))
    assess(t)
    for tag in ("panels","decision"):assert t[tag]==list(table("flybalance",tag))
    print("FLYBALANCE",len(t["fits"]),len(t["outputs"]),t["decision"])
