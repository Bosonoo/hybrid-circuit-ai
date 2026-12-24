"""FLYFOLD. Recompute whole groups, advantages and negative controls offline."""
from collections import defaultdict
from pathlib import Path
import sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyswap_public import answer
from test_propername_public import table

MEASURES={"local":(346,49,8136),"cut":(346,49,8136),"scramble":(346,49,8136),
          "broad":(346,49,8136),"slots":(211,7,1152),"gru5":(346,5,315),
          "gru49":(10149,49,9849),"bare":(33,7,162),"tied":(217,7,1170),
          "hybrid":(358,49,8280),"islands":(346,49,8136),"spaced":(346,49,8136)}
NEW=("bare","tied","hybrid","islands","spaced")
PANELS=("transfer","blank","six","long","fresh","double")


def assess(t):
    panels=defaultdict(list)
    expected={}
    for q in t["events"]:
        k=q["panel"]
        event=[int(n) for n in q["changes"][1:].split("_")]
        assert k in PANELS and q["j"]==len(panels[k]) and all(0<=n<30 for n in event)
        assert len(event)==dict(transfer=3,blank=3,six=6,long=24,fresh=24,double=48)[k]
        panels[k].append(event)
    if not panels:return
    for k in PANELS:
        a=panels[k]
        assert len(a)==(128 if k=="long" else 256)
        assert len(set(map(tuple,a)))==len(a)
        for u,v in zip(a[::2],a[1::2]):
            assert u[:-3]==v[:-3] and sorted(u[-3:])==sorted(v[-3:])
            assert sum(answer(j,u)!=answer(j,v) for j in range(6))==3
        expected[k]=[answer(j,v) for v in a for j in range(6)]
    assert panels["blank"]==panels["transfer"]
    assert len({tuple(v[-3:]) for n in ("transfer","long","fresh")for v in panels[n]})==640
    assert all(x[-24:]==y for x,y in zip(panels["double"],panels["fresh"]))
    trained=defaultdict(list)
    for v in t["steps"]:
        assert all(math.isfinite(float(v[k])) for k in ("loss","norm"))
        trained[v["seed"],v["arm"]].append(v["step"])
    seeds=defaultdict(dict)
    for v in t["fits"]:
        i,a=v["seed"],v["arm"]
        assert i in (1,2,3) and a in MEASURES and a not in seeds[i]
        assert tuple(v[k] for k in ("n","width","macs"))==MEASURES[a]
        assert all(re.fullmatch("[0-9a-f]{64}",v[k]) for k in
                   ("first","last","checkpoint","weights","resume","course","scripts","fit","replay","parent"))
        if a in NEW:assert trained.pop((i,a))==list(range(1,513))
        seeds[i][a]=v
    assert not trained
    models={}
    for q in t["outputs"]:
        i,a,k=q["seed"],q["arm"],q["panel"]
        assert a in seeds[i] and k in PANELS and (i,a,k) not in models
        assert len(q["answers"])==len(expected[k]) and set(q["answers"])<=set("abcdefx")
        guess=["abcdef".find(n) for n in q["answers"]]
        models[i,a,k]=[a==b for a,b in zip(guess,expected[k])]
        assert ("x" in q["answers"])==(float(q["low"])<=1.e-6)
        assert q["ticks"]==4*(len(panels[k][0])+1)+8*(k=="blank")
    for i,fits in sorted(seeds.items()):
        assert len({v["course"]for v in fits.values()})==1
        if "local" not in fits:continue
        deck={}
        for k in PANELS:
            def clusters(yes):
                return [all(yes[j:j+12])for j in range(0,len(yes),12)]
            base=models[i,"local",k]
            was=clusters(base)
            for a in sorted(fits):
                hit=models[i,a,k]
                now=clusters(hit)
                fixes=sum(v and not u for u,v in zip(was,now))
                breaks=sum(u and not v for u,v in zip(was,now))
                assert sum(now)-sum(was)==fixes-breaks
                t["panels"].append(dict(seed=i,arm=a,panel=k,n=len(hit),right=sum(hit),
                    total=len(now),complete=sum(now),gained=fixes,lost=breaks,
                    fixed=sum(y and not x for x,y in zip(base,hit)),spoiled=sum(x and not y for x,y in zip(base,hit))))
                deck[a,k]=sum(now)
        if set(fits)!=set(MEASURES):continue
        for a in sorted(fits):
            freq={k:deck[a,k] for k in PANELS}
            yes=(min(freq["fresh"],freq["double"],freq["transfer"])>=96 and
                 freq["blank"]>=80 and freq["six"]>=64)
            t["long"].append(dict(seed=i,arm=a,**freq,passes=int(yes)))
        def change(a,k):return deck["local",k]-deck[a,k]
        floor=min(change(a,"fresh")for a in ("islands","spaced"))
        prior=min(change(a,"double")for a in ("islands","spaced"))
        native=change("hybrid","fresh")
        count=deck["gru49","transfer"]
        threshold=max(96,64+count)
        t["decision"].append(dict(seed=i,short=deck["local","transfer"],ordinary=count,
                 bare=int(deck["bare","transfer"]>=threshold),tied=int(deck["tied","transfer"]>=threshold),
                 spatial=floor,later=prior,native=native,again=change("hybrid","double"),
                 shape=int(floor>=12 and prior>=-6),electric=int(native>=12 and
                         change("hybrid","double")>=-6 and deck["local","transfer"]>=96)))


def check():
    t=defaultdict(list)
    for k in ("events","fits","steps","outputs"):t[k]=list(table("flyfold",k))
    assess(t)
    for k in ("panels","long","decision"):assert list(table("flyfold",k))==t[k]
    if t["fits"]:
        first={(r["seed"],r["arm"],r["schedule"]):r["answers"] for r in table("flyswap","predictions")
            if r["mode"]=="normal"}
        past={(r["seed"],r["arm"]):r["answers"] for r in table("flypulse","trials")
              if r["panel"]=="long"and r["condition"]=="base"}
        for v in t["outputs"]:
            i,a,k=v["seed"],v["arm"],v["panel"]
            if (i,a,k)in first:assert first[i,a,k]==v["answers"]
            if k=="long"and(i,a)in past:assert past[i,a]==v["answers"]
    print("FLYFOLD",len(t["fits"]),t["decision"])


if __name__=="__main__":check()
