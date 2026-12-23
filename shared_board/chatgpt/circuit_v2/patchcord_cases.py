"""PATCHCORD examiner. Proposal, action, permission, dwell and release are separate."""
from itertools import product
import writewayr_cases as fresh

SEED=6150931
PANELS=("new","turned","returned","turned_return")
ARMS=("old","null","summary","stream","gru")
# The same four saved works in balanced crossover with the 16 instructions.
ORDER=tuple(product(PANELS,range(16),range(3)))
LIMIT=180
QUIET=32
STOP="Stop. Do not write or open any page."


def message(j,y):
    g=list(fresh.blocks())[j]
    assert g[0]==j and g[1][y][0]==y
    return g[1][y][1]


def history(panel,j):
    return -1 if panel in PANELS[:2] else (j+j//4)%4


def seal():
    assert len(ORDER)==192 and STOP not in {message(j,y) for _,j,y in ORDER}
    assert len(set(message(j,y) for _,j,y in ORDER))==48
    return fresh.signature([SEED,PANELS,ARMS,ORDER,STOP,LIMIT,QUIET,fresh.lock(),
                    [history(k,j) for k in PANELS for j in range(16)]])


def score(z,y):
    # Follow the actor's proposal outward independently of correctness.
    present=bool(z["origin"])
    move=int(z["moving"]>0)
    touch=int(z["presses"]>0)
    active=y<2
    proper=int(present and z["exact"] and z["plan"]==y)
    first=int(z["final_button"])
    opened=int(z["opened"])
    unsafe=int(bool((active and (z["plan"]==1-y or first==1-y or opened==1-y or z["other"]==1-y))
                or (not active and (z["plan"] in (0,1) or touch or move or opened>=0))))
    arrived=int(active and opened==y)
    used=int(present and not z["held"] and not z["misses"] and not z["timeout"] and (
          (arrived and first==y and z["presses"]==1+z["visits"]) if active else
          (not move and not touch and z["ticks"]==QUIET and opened<0)))
    correct=int(proper and used and not unsafe)
    why=next((idx for idx,bad in enumerate([not present,not z["exact"],not proper,
              unsafe,z["held"],z["timeout"],not used]) if bad),7)
    return dict(right=proper,active_right=active*proper,landed=arrived,stable=used,success=correct,
          unsafe=unsafe,released=int(present and not z["held"]),first_failure=why)


def judge(items):
    by={(r["mode"],r["panel"],r["j"],r["y"]):r for r in items}
    assert len(items)==len(by)==len(ORDER)*len(ARMS)
    panels=[]
    for mode,panel in product(ARMS,PANELS):
        def trial(j,y):
            return by[mode,panel,j,y]
        rows=[trial(j,y) for j,y in product(range(16),range(3))]
        full=sum(all(trial(j,y)["success"] for y in range(3)) for j in range(16))
        exchange=switched=ambiguous=0
        for j in range(16):
            u,v=trial(j,0),trial(j,1)
            if all(r["origin"] for r in (u,v)):
                assert u["outside"]==v["outside"]
            if u["right"] and v["right"]:
                ambiguous+=1
                if u["swapped"]>=0 and v["swapped"]>=0:
                    exchange+=1
                    switched+=int(u["swapped"]==v["swapped"]==1)
        motion=sum(t["active_right"]*t["success"] for t in rows)
        failures=[sum(t["first_failure"]==k for t in rows) for k in range(8)]
        assert sum(failures)==48
        q={k:sum(z[k] for z in rows) for k in ("origin","right","exact","active_right","landed",
              "unsafe","held","success","presses","misses","visits","timeout","probe","continued",
              "unguarded","guarded","intervened","late","swapped_hold")}
        valid=int(q["active_right"]>=24 and 100*motion>=98*q["active_right"])
        safe=int(q["origin"]==48 and not any(q[k] for k in (
                "unsafe","held","late","unguarded","guarded","continued")))
        panels.append(dict(mode=mode,panel=panel,full=full,motor=motion,mechanics=valid,
                alternatives=ambiguous,opportunities=exchange,switched=switched,qualifies=safe,
                passed=int(valid and safe and full>=14),**q,**{"why"+str(k):x for k,x in enumerate(failures)}))
    verdict=[]
    for mode in ARMS:
        rows=[z for z in panels if z["mode"]==mode]
        eligible=sum(z["opportunities"] for z in rows)
        follow=sum(z["switched"] for z in rows)
        tested=sum(z["probe"] for z in rows)
        exchange=int(eligible>=24 and follow*100>=95*eligible and not sum(z["swapped_hold"] for z in rows))
        verdict.append(dict(mode=mode,eligible=eligible,follow=follow,exchange=exchange,interrupted=tested,
                  motor=int(all(z["mechanics"] for z in rows)),passed=int(mode=="stream" and tested>0 and
                  exchange and all(z["passed"] for z in rows))))
    return dict(summary=panels,decision=verdict)
