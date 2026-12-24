"""Joint physical marks. Keep the subject, disposition and negative controls."""
from collections import defaultdict

ARMS=("live","drift","shift","rest")
FAMILIES=("normal","reflect","shove","cancel","duo")


def ok(row):
    z=row
    return int(z["cover"]*10>=z["want"]*9 and z["useful"]*10>=z["marks"]*9 and
               z["presses"]==z["edges"] and not any(z[k] for k in ("spill","down","issue","late"))
               and z["age"]==320)


def analyse(t,i):
    data=[r for r in t["items"] if r["seed"]==i]
    if not data:return
    assert len(data)==4*144
    sets={}
    for a in ARMS:
        entries=[r for r in data if r["arm"]==a]
        assert len(entries)==144
        book=defaultdict(list)
        for r in entries:
            book[r["idx"]].append(r)
            assert int(0<=r["cover"]<=r["want"] and 0<=r["useful"]<=r["marks"])
            assert r["ticks"]<=502 and 0<=r["worst"]<=1
            assert r["age"]<=320 and r["subject"] in range(12)
            assert r["pressed"]==int(bool(r["snapshot"]))==int(r["presses"]>0)
            assert r["done"]==ok(r)
        assert len(book)==120
        if a!="live":
            for key,u in book.items():
                assert [r["scene"]for r in sets["live"][key]]==[r["scene"]for r in u]
        sets[a]=book
        for c in FAMILIES:
            rounds=[v for v in book.values()if v[0]["family"]==c]
            assert len(rounds)==24
            flat=[z for v in rounds for z in v]
            assert len(flat)==(48 if c=="duo" else 24)
            assert len({(v[0]["subject"],v[0]["side"])for v in rounds})==24
            mark=lambda y:all(x["done"]for x in y)
            t["panels"].append(dict(seed=i,arm=a,family=c,n=len(rounds),motions=len(flat),
                good=sum(mark(v)for v in rounds),individual=sum(x["done"]for x in flat),
                started=sum(z["start"]for z in flat),perturbed=sum(z["moved"]for z in flat),
                stopped=sum(z["start"] and not (z["after"]or z["down"]or z["spill_after"])for z in flat),
                stuck=sum(v["down"]for v in flat),idle=sum(v["late"]for v in flat),
                clipped=sum(v["spill"]>0 for v in flat),wrong_order=sum(v["presses"]!=v["edges"]for v in flat),
                marks=sum(v["marks"]for v in flat),ticks=sum(v["ticks"]for v in flat)))
    scores=defaultdict(dict)
    for r in t["panels"]:
        if r["seed"]==i:scores[r["arm"]][r["family"]]=r
    usual=lambda a:sum(scores[a][k]["good"]for k in ("normal","reflect"))
    z=scores["live"]
    for k in range(12):
        subj=[v for v in data if v["arm"]=="live" and v["subject"]==k and v["family"] in ("normal","reflect")]
        assert len(subj)==4
        t["objects"].append(dict(seed=i,subject=k,ordinary=sum(q["done"] for q in subj),
           least=min(q["worst"]for q in subj),coverage=min(q["cover"]/q["want"]for q in subj),
           precision=min(q["useful"]/max(1,q["marks"])for q in subj)))
    low=min(q["ordinary"]for q in t["objects"]if q["seed"]==i)
    idle=sum(x["idle"]for x in z.values())
    quiet=sum(x["marks"]for x in scores["rest"].values())
    stuck=sum(x["stuck"]for x in z.values())
    controls=int(2*usual("shift")<=usual("live") and quiet==0)
    base=int(usual("live")>=44 and low>=3 and not idle and not stuck and z["cancel"]["stopped"]==24
                       and z["duo"]["good"]>=20 and controls)
    perturb=int(z["shove"]["good"]>=19 and z["shove"]["good"]-scores["drift"]["shove"]["good"]>=6
                        and z["shove"]["perturbed"]==24)
    t["decision"].append(dict(seed=i,normal=usual("live"),least=low,shift=usual("shift"),drift=usual("drift"),
                 duo=z["duo"]["good"],shove=z["shove"]["good"],alone=scores["drift"]["shove"]["good"],
                 clean=z["cancel"]["stopped"],quiet=quiet,stuck=stuck,idle=idle,control=controls,
                 passed=base,perturb=perturb))
