"""FARECHECK. Recreate matched trips and score the crossings by case."""
import functools,random,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_anchorline_public as an
from test_anchorline_public import c,u,N,TYPES,CASES,table

FAMILIES = u.p.FAMILIES
DECKS = ("original","fresh","multiple")
MODES = ("advance","protect","trace","side")
PROBES = (4,5,8,12,16,24,32)
INPUT = ("fits","paths")
AFTER = ("times","totals","decisions")


def events(deck):
    return (4,8,16,24) if deck=="multiple" else (4,)


@functools.lru_cache(None)
def routes(deck):
    if deck=="original": return an.histories()
    if deck=="multiple": return routes("fresh")
    assert deck=="fresh"
    rand = random.Random(9449911)
    seen = set(zip(*an.histories()[1][1:]))
    inverse = {(a,t):b for panel in c.deck() for a,b,t in panel}
    start = list(range(N))*(CASES//N)
    commands = [[] for _ in range(32)]
    for dest in range(N):
        for _ in range(4):
            walk = tuple(rand.randrange(N) for _ in range(31))
            assert walk not in seen
            seen.add(walk)
            commands[0].extend(inverse[a,dest] for a in range(N))
            for step,op in zip(commands[1:],walk,strict=True): step.extend([op]*N)
    assert len(seen)==184
    return start,commands


@functools.lru_cache(None)
def truth(deck):
    here,orders = routes(deck)
    steps = {(a,b):y for p in c.deck() for a,b,y in p}
    location = []
    for commands in orders:
        here = [steps[x,v] for x,v in zip(here,commands,strict=True)]
        location.append(here)
    return location


def recount(t,deck,paths,tag,old):
    cl = {(p["branch"],p["leg"]):p for p in paths}
    assert set(cl)=={(b,j)for b in MODES for j in PROBES} and len(cl)==len(paths)
    actual = truth(deck)
    begin = routes(deck)[0]
    seen,ended = {},{}
    for leg in PROBES:
        first = cl["advance",leg]
        for branch in MODES:
            z = cl[branch,leg]
            if leg==4: assert {**z,"branch":"advance"}==first
            if deck=="original" and branch in ("side","advance") and leg in (4,32):
                prior = old["travel" if branch=="side" else "ask",leg]
                for k in ("station","mistake","answer","before","after","scores"): assert z[k]==prior[k],k
            choices = u.letters(z["answer"],CASES)
            correct = [x==y for x,y in zip(choices,begin,strict=True)]
            position = u.letters(z["station"],CASES)
            wrong = an.faults(z["mistake"])
            assert all(0<=j<=leg for j in wrong)
            assert all(z==y if f==0 else z!=y if f==leg else True
                       for z,y,f in zip(position,actual[leg-1],wrong,strict=True))
            if branch in seen:
                prior,last,all_right,first_miss = seen[branch]
                assert all(x==y if y else not x or x>last for x,y in zip(wrong,prior,strict=True))
            else:
                all_right = [True]*CASES
                first_miss = [0]*CASES
            first_miss = [x or (0 if ok else leg) for x,ok in zip(first_miss,correct,strict=True)]
            if leg in events(deck) or leg==32:
                all_right = [x and y for x,y in zip(all_right,correct,strict=True)]
            seen[branch] = wrong,leg,all_right,first_miss
            assert 0<=z["hold_ppm"]<=1000000 and z["distance_ppm"]>=0
            t["times"].append(dict(**tag,deck=deck,leg=leg,branch=branch,origin=sum(correct),
                through=wrong.count(0),first_lost=first_miss.count(leg),ever_lost=CASES-first_miss.count(0),
                previous_correct=sum(all_right),joint=sum(x and not y for x,y in zip(all_right,wrong,strict=True)),
                ties=choices.count(N),retention=z["hold_ppm"],distance=z["distance_ppm"],
                margin=z["margin_ppm"]))
            if leg==32: ended[branch] = correct,wrong,all_right
    base,normal = ended["advance"][0],ended["side"][0]
    repairs = {}
    for b in MODES:
        which,wrong,all_right = ended[b]
        better = sum(y and not x for x,y in zip(base,which,strict=True))
        worse = sum(x and not y for x,y in zip(base,which,strict=True))
        repairs[b] = better-worse
        assert sum(which)==sum(base)+repairs[b]
        t["totals"].append(dict(**tag,deck=deck,branch=b,n=CASES,
            answered=sum(which),travel=wrong.count(0),joint=sum(x and not y for x,y in zip(all_right,wrong,strict=True)),
            repairs=better,spoils=worse,agrees=sum(x==y for x,y in zip(
                cl["side",32]["answer"],cl[b,32]["answer"],strict=True)if x!=".")))
    lost = sum(normal)-sum(base)
    p = ended["protect"]
    travel = p[1].count(0)
    preserved = sum(x and not y for x,y in zip(p[2],p[1],strict=True))
    safe = 100*(ended["side"][1].count(0)-travel)<=2*CASES
    approved = (safe and 10*sum(p[0])>=9*CASES and 4*travel>=3*CASES and 10*preserved>=7*CASES)
    effect = -1 if 10*lost<CASES else int(safe and 5*repairs["protect"]>=4*lost and 5*repairs["trace"]<=lost)
    t["decisions"].append(dict(**tag,deck=deck,lost=lost,protected=repairs["protect"],trace_only=repairs["trace"],
                               dominates=effect,passes=int(approved)))


def check(t):
    ref = {(x["learner"],x["seed"],x["mode"],x["branch"],x["leg"]):x
           for x in table("anchorline","answers") if x["arm"]=="feedback"}
    seen = set()
    for p in t["fits"]:
        f,i = key = p["learner"],p["seed"]
        assert f in FAMILIES and i in (1,2,3) and key not in seen
        seen.add(key)
        assert p["old"]==c.seal(routes("original")) and p["new"]==c.seal(routes("fresh"))
        if not p["checked"]: continue
        for mode in TYPES:
            tag = dict(learner=f,seed=i,mode=mode)
            old = {(b,k):ref[f,i,mode,b,k] for b in ("ask","travel")for k in (4,32)}
            groups = {}
            for deck in DECKS:
                paths = [v for v in t["paths"]if all(v[k]==q for k,q in tag.items()) and v["deck"]==deck]
                for z in paths:
                    if deck!="original":
                        if deck=="fresh": groups[z["branch"],z["leg"]]=z
                        elif z["leg"]<=8 or z["branch"]=="side":
                            assert {**z,"deck":"fresh"}==groups[z["branch"],z["leg"]]
                recount(t,deck,paths,tag,old)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t = defaultdict(list)
    for key in INPUT: t[key].extend(table("farecheck",key))
    assert t["fits"]
    check(t)
    for key in AFTER: assert t[key]==list(table("farecheck",key)),key
    print("FARECHECK",len(t["fits"]),len(t["decisions"]))
