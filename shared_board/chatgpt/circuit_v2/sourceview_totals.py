"""SOURCEVIEW. Matched evidence, access, harms, and opportunity cost."""
from collections import defaultdict
from fractions import Fraction

NAMES=("name","other")
REPORT=("job","tool","effect")
QUIET=("quiet","second")
ASK=NAMES+REPORT+("hello",)+QUIET
ARMS=("old","free","source","seek","risk","low","always","blank","wrong","gru")
GROUPS={"own":NAMES,"account":REPORT,"greet":("hello",),"silent":QUIET}


def tally(t,seed):
    rows=[z for z in t["scores"]if z["seed"]==seed]
    if not rows:return
    data=defaultdict(dict)
    for z in rows:
        key=(z["panel"],z["j"],z["delay"],z["question"])
        assert z["mode"]in ARMS and key not in data[z["mode"]]
        assert z["read"]<=z["access"]and z["right"]<=z["stop"]<=z["available"]
        data[z["mode"]][key]=z
    old=data["old"]
    panels=sorted({k[0]for k in old})
    expected={(f,j,d,q)for f in panels for j in range(4)for d in range(2)for q in ASK}
    assert all(data[a].keys()==expected for a in ARMS)
    marks={}
    for a in ARMS:
        track=data[a]
        counts=dict()
        for task,ask in GROUPS.items():
            keys=sorted(k for k in old if k[-1] in ask)
            def add(field):return sum(track[k][field]for k in keys)
            def changes(comp):
                return [sum(track[k]["right"]==n and data[comp][k]["right"]==1-n for k in keys)
                          for n in (1,0)]
            fixes,spoils=changes("old")
            repairs,harms=changes("source")
            total=add("right")
            counts[task]=total
            counts[task+"_visits"]=add("access")
            counts[task+"_harm"]=spoils
            counts[task+"_new"]=sum(track[k]["speech"]and not old[k]["speech"]for k in keys)
            t["groups"].append(dict(seed=seed,mode=a,task=task,n=len(keys),right=total,
                active=add("speech"),masked=add("blocked"),visits=add("access"),located=add("focus"),
                intact=add("read"),right_route=add("appropriate"),correction=fixes,spoiled=spoils,
                gain=repairs,cost=harms,heard=add("seen"),traces=add("available"),
                matched_names=add("swap_match"),changed=counts[task+"_new"]))
        marks[a]=counts
    for a in ("seek","risk","low","gru","always"):
        expected_gain=Fraction(0)
        observed=0
        for q in NAMES:
            for delay in (0,1):
                keys=sorted(k for k in old if k[2:]==(delay,q))
                access=sum(data[a][k]["access"]for k in keys)
                baseline=sum(data["source"][k]["right"]for k in keys)
                delta=sum(data["always"][k]["right"]for k in keys)-baseline
                # Isolate access at the observed times from changing the
                # report policy on turns where the model did not inspect.
                chosen=sum((data["always"][k]["right"]-data["source"][k]["right"])
                           for k in keys if data[a][k]["access"])
                observed+=chosen
                chance=Fraction(access*delta,len(keys))
                expected_gain+=chance
                t["need"].append(dict(seed=seed,mode=a,question=q,delay=delay,n=len(keys),
                   access=access,source=baseline,possible=delta,gain=chosen,uniform=float(chance)))
        v=marks[a]
        base=marks["old"]
        full=marks["seek"]
        off=sum(v[k+"_visits"]for k in ("account","greet","silent"))
        cover=v["own"]-base["own"]
        lost_blank=v["own"]-marks["blank"]["own"]
        lost_other=v["own"]-marks["wrong"]["own"]
        legacy=int(v["account"]>=base["account"]and v["greet"]>=base["greet"])
        safe=int(v["silent_new"]==v["silent_harm"]==0 and off<=2)
        less=full["own_visits"]-v["own_visits"]
        fresh=next(x for x in t["fits"]if x["seed"]==seed and x["mode"]=="inspect")
        done=2==len(panels)
        gain=int(done and a=="seek" and v["own"]>=28 and cover>=4 and min(lost_blank,lost_other)>=3
              and fresh["located"]>=.9*fresh["held"]and legacy and safe)
        # The risk gate can only affect requests marked for inspection by
        # seek. Confirm its own decisions and read outcomes coincide.
        if a in ("seek","risk","low"):assert observed==v["own"]-marks["source"]["own"]
        selective=int(done and a=="risk" and less>=4 and v["own"]>=full["own"]-1 and observed>0
                      and observed>expected_gain and legacy and safe)
        t["decision"].append(dict(seed=seed,mode=a,panels=len(panels),names=v["own"],gain=cover,
            blank=lost_blank,exchanged=lost_other,relationships=v["account"],greetings=v["greet"],
            quiet=v["silent"],unwanted=v["silent_new"],inspections=v["own_visits"],extraneous=off,
            saves=less,repair=observed,expected=float(expected_gain),prior=legacy,safe=safe,
            selection=gain,need=selective))
