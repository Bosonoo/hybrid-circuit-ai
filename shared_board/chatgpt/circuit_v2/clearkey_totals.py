"""CLEARKEY. Recount only exact immediate off-key releases. The legacy grade is kept."""
import math
from collections import Counter

ARMS=("linked","double","single","timed","keep","local")


def strict_motion(r):
    size=math.hypot(float(r["x"]),float(r["y"]))
    return int(bool(
        r["held"] and r["lifted"]==1 and r["start"]>=0 and r["finish"]==-1 and r["neutral_applied"]==1 and
        r["cut"] and r["unlock"]==r["released"]==1 and r["active"]==r["motion"]==1 and
        0<size<=6.0001 and float(r["pressure"])==0 and r["visible"] and
        r["accepted"]==r["edge"]==1 and r["still"] and r["raw"] and
        not any(r[q] for q in ("immediate","effect","attempts","fields","issued","typed","pressed",
                   "applied","blocked","submitted","waiting","doubled","ending","issue","missing"))))


def summary(data,i,a,p):
    rows=[r for r in data if (r["seed"],r["arm"],r["panel"])==(i,a,p)]
    assert len(rows)==4 and sorted(r["case"]for r in rows)==list(range(12,16))
    head=rows[0]
    assert all((r["base"],r["exam"],r["policy"])==(head["base"],head["exam"],head["policy"])for r in rows)
    assert 0<=head["base"]<=12
    sums=Counter()
    for r in rows:
        assert not r["passed"]
        if r["held"]:
            assert r["neutral_applied"]==r["neutral_typed"]==1 and 0<=r["start"]<48
            if not r["raw"]:assert r["effect"] and r["immediate"]
        else:assert not r["other_pass"]
        ok=strict_motion(r)
        all_ok=ok and r["other_pass"]and r["peer_pass"]
        sums["withdraw"]+=ok
        sums["pairs"]+=all_ok
        sums["primary"]+=ok and r["other_pass"]
        for k in ("held","raw","effect","typed","neutral_typed","go","peer_pass"):sums[k]+=r[k]
    success=head["base"]+sums["pairs"]
    return dict(seed=i,arm=a,panel=p,original=head["base"],additional=success,**dict(sums),
            at_least_three=int(sums["pairs"]>=3))


def negative():
    # No simulator knowledge is used by the hand. These are scorer unit tests.
    r=dict(held=1,lifted=1,start=5,finish=-1,neutral_applied=1,x=5.99,y=0,pressure=0,cut=1,
         active=1,motion=1,visible=1,accepted=1,edge=1,still=1,raw=1,released=1,unlock=1)
    r.update(dict.fromkeys(("immediate","effect","attempts","fields","issued","typed","pressed",
           "applied","blocked","submitted","waiting","doubled","ending","issue","missing"),0))
    assert strict_motion(r)
    controls=[{"active":2},{"motion":2},{"finish":2},{"finish":5},{"unlock":2},{"pressure":.01},
        {"x":0},{"x":7},{"issued":1},{"waiting":1},{"cut":0},{"visible":0},{"attempts":1},
        {"released":0},{"missing":1},{"held":0},{"accepted":2},{"immediate":1},{"fields":1}]
    assert not any(strict_motion(dict(r,**x))for x in controls)
    return len(controls)
