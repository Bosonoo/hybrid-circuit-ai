"""TRAMLINE. Grade synthetic codes and changes against the same parent without torch."""
import math,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as c
from test_propername_public import table
from test_education_public import table as education

INPUT=("cuts","probes","partial","snapshots","steps","trials","forms","ordinary","old","shortexam","replies")
DERIVED=("changes","endpoints","kept","decisions")
N=114


def split(token):
    label=token.replace(".","")
    assert token==c.code(label)
    return label


def grade(token,y):
    vals=split(token)
    assert len(vals)==len(y)and set(vals)<=set("abcdefghijklmnopqrstuvwxy")
    return [int(v==c.c.SYMBOLS[j])for v,j in zip(vals,y,strict=True)]


def summarize(row,key):
    raw=grade(row["unmasked"],key)
    kept=grade(row["masked"],key)
    stops=split(row["stops"])
    assert len(stops)==N and set(stops)<=set("nyx")
    full=sum(o=="y"and a for o,a in zip(stops,kept,strict=True))
    assert (row["raw"],row["chosen"],row["complete"],row["ended"])==(sum(raw),sum(kept),full,stops.count("y"))
    assert row["raw_ties"]==row["unmasked"].count("x")
    assert row["ties"]==sum(a=="x"or b=="x"for a,b in zip(split(row["masked"]),stops,strict=True))


def changed(t,s,main,old):
    key=lambda z:(z["seed"],z["arm"])
    k=key(s)
    vals=[q for q in t["ordinary"]if key(q)==k and q["subject"]=="all"]
    assert len(vals)==1 and k[0]in main
    z,prior=vals[0],main[k[0]]
    for v in (z,prior):
        assert v["visits"]==192 and v["quiet"]==84 and v["attempts"]==384
    actual=[q for q in t["replies"]if key(q)==k]
    assert len(actual)==384
    for name in ("exact","unwanted","quiet","blocked"):
        assert sum(v[name]for v in actual)==z[name]
    assert sum(all(v["exact"]for v in actual if v["case"]==j)for j in range(192))==z["complete"]
    new={q["task"]:0 for q in old[k[0]]}
    testold=[q for q in t["old"]if key(q)==k]
    assert len(testold)==len(old[k[0]])==96
    diff={}
    for task in sorted(new):
        groups=[]
        for rows in (testold,old[k[0]]):
            subset=[v for v in rows if v["task"]==task]
            assert sorted(v["j"]for v in subset)==list(range(24))
            groups.append(sum(v["exact"]for v in subset))
        diff[task]=groups[0]-groups[1]
    diff.update(visits=z["complete"]-prior["complete"],unwanted=z["unwanted"]-prior["unwanted"],
                speech=z["exact"]+z["unwanted"]-prior["exact"]-prior["unwanted"])
    safe=all(100*diff[task]>=-2*24 for task in new)and diff["visits"]>=0 and diff["unwanted"]<=0
    t["kept"].append(dict(seed=k[0],arm=k[1],**diff,safe=int(safe)))
    return int(safe)


def check(t):
    key=lambda z:(z["seed"],z["arm"])
    groups=lambda name,k:[x for x in t[name]if key(x)==k]
    ordinary={x["seed"]:x for x in education("ordinary")if x["subject"]=="all"and x["arm"]=="parent"}
    old=defaultdict(list)
    for q in education("old"):
        if q["arm"]=="parent":old[q["seed"]].append(q)
    seen=set()
    reached={}
    for p in t["probes"]:
        k=key(p)
        assert k not in seen and k[1]in c.ARMS and k[0]in (1,2,3)
        seen.add(k)
        assert p["total"]==52464160 and p["trained"]==4097280 and p["states"]==28197
        assert p["deck"]==c.DECK and p["distinct"]==415 and p["steps"]==200
        assert p["permit"]==int(float(p["projected"])<=6000 and int(p["peak"])<=13*2**29)
        assert p["full"]!=p["altered"]and float(p["gap"])>=0
        assert float(p["decay"])==(0 if k[1]=="plain"else 2)and float(p["rate"])==.0003
        shots=groups("snapshots",k)
        assert [v["step"]for v in shots]==list(c.SAVES[:len(shots)])
        entries=groups("steps",k)
        if not entries:continue
        assert p["permit"]and shots and entries[-1]["step"]==shots[-1]["step"]
        gold=c.labels(k[1])
        previous=None
        for j,z in enumerate(entries):
            assert z["step"]==j*c.SAMPLES
            for name,truth in zip(("practice","monitor"),gold[:2],strict=True):
                hits=grade(z[name+"_code"],truth)
                assert z[name]==sum(hits) and z[name+"_ties"]==z[name+"_code"].count("x")
                assert float(z[name+"_loss"])>=0 and 0<=float(z[name+"_prob"])<=1
            if previous is not None:
                diff=[x-y for x,y in zip(hits,previous,strict=True)]
                t["changes"].append(dict(seed=k[0],arm=k[1],step=z["step"],repairs=diff.count(1),spoils=diff.count(-1)))
            previous=hits
        complete=groups("trials",k)
        if not complete:continue
        assert len(entries)==1281 and len(complete)==1
        trial=complete[0]
        assert trial["anchor"]==p["parent"]and trial["end"]==32000 and trial["restarted"]==10
        assert trial["trained"]==shots[-1]["trained"]and trial["trained"]!=shots[0]["trained"]
        assert float(trial["elapsed"])<=6000 and int(trial["peak"])<=13*2**29
        if not trial["replayed"]:continue
        forms=groups("forms",k)
        assert [q["form"]for q in forms]==list(range(4))
        for q in forms:summarize(q,gold[2])
        ref=forms[0]
        marks=c.c.measure(entries,ref["raw"])
        extra=c.c.stability(entries,marks)
        ok=int(marks["delayed"]and ref["complete"]*10>=9*N)
        transfer=int(all(q["complete"]*10>=8*N for q in forms[1:]))
        retained=changed(t,trial,ordinary,old)
        reached[k]=dict(seed=k[0],arm=k[1],**marks,dips=extra["dips"],mid=extra["mid"],minimum=extra["minimum"],
                      late_steady=extra["late_steady"],whole=ref["complete"],success=ok,changed=transfer,kept=retained)
        t["endpoints"].append(reached[k])
    for a in c.ARMS:
        rs=[r for (i,m),r in reached.items()if m==a]
        sh=[r for (i,m),r in reached.items()if m=="shuffled"]
        if len(rs)!=3:continue
        clear=int(all(max(r["reserved"],r["whole"])*10<9*N for r in sh))if len(sh)==3 else -1
        clean=int(a!="shuffled"and clear==1 and all(r["success"]for r in rs))
        t["decisions"].append(dict(arm=a,mastered=sum(r["mastery"]>=0 for r in rs),
             success=sum(r["success"]for r in rs),clear=clear,rule=clean,
             transfer=int(clean and all(r["changed"]for r in rs)),
             candidate=int(clean and all(r["changed"]and r["kept"]for r in rs))))
    for name in INPUT:assert all(key(r)in seen for r in t[name])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for name in INPUT:t[name]=list(table("tramline",name))
    assert t["probes"]
    check(t)
    for name in DERIVED:assert list(table("tramline",name))==t[name],name
    print("TRAMLINE",len(t["probes"]),len(t["trials"]),t["endpoints"],t["decisions"])
