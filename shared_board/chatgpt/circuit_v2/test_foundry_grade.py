"""FOUNDRY. A perfect synthetic writer, seven failure modes and matched controls."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_cases as case
from foundry_grade import judge,screen
from foundry_counts import total,ALL
from foundry_cases import pin,ARMS,TRIALS,deck,OBJECTS,EVENTS


def answer(line):
    return line,[8]if line else [],True,[8,3]if line else[3],[],0


def fixture():
    rows=[]
    for j,z in enumerate(deck()):
        _,pair,f,g,o,_,roles,_,_=z
        knobs=list(case.choose(random.Random(j)))
        for k in range(2):
            knobs[-1]=k
            script=case.line(pair,f,o,g,knobs,"act")[-1]
            text=case.c.text(script,roles[0])
            goal=pair[g]
            assert screen(text,roles,goal)["strict"]
            assert not screen(text,roles[::-1],goal)["strict"]
            assert not screen(text,roles,pair[1-g])["strict"]
            e=EVENTS[goal]
            for bad in (text.replace(e.problem[k],""),text.replace(e.finish[k],e.finish[1-k]),
                       text.replace(e.result.capitalize(),EVENTS[pair[1-g]].result.capitalize()),
                       text.replace(roles[0][1],roles[1][1]),text.replace(roles[0][2],roles[1][2])):
                assert not screen(bad,roles,goal)["strict"]
        for p in TRIALS:
            out=answer(roles[0][0]if p=="ask"else""if p=="quiet"else text)
            correct=answer(roles[1][2])
            r=judge(out,correct,[answer("")],z,p)
            assert r["whole"]
            assert not judge(out,correct,[answer("hi")],z,p)["whole"]
            assert not judge(out,answer(roles[0][2]),[answer("")],z,p)["whole"]
            rows.append(dict(j=j,**r))
    return rows


def check():
    cases=fixture()
    valid=case.validate()
    fits=[];steps=[];runs=[];items=[];prior=[]
    for a in ALL:
        if a!="initial":
            teach=[dict(seed=1,arm=a,j=j,plain=int(j>64),rehearsal=0,return_grad=1,grad=3,probe=int(j<=5),
                        **dict.fromkeys("ticks live pieces marked lesson aligned written retained prompt precise changed routes loss".split(),2))
                    for j in range(1,641)]
            steps.extend(teach)
            fits.append(dict(seed=1,arm=a,series=pin(teach),model=a,total=52721688,adjust=4734929,replay=10,
                       deck=valid,parent="p",start="initial",final="checked",package="safe"))
        sample=[]
        for r in cases:
            q=dict(r,seed=1,arm=a)
            if a!="vary"and r["flip"]:q.update(miss="follow",later=0,whole=0)
            sample.append(q)
        items.extend(sample)
        other=[dict(seed=1,arm=a,whole=1,ready=1,blocked=0,target=0,silent=0)for _ in range(216)]
        prior.extend(other)
        runs.append(dict(seed=1,arm=a,deck=valid,items=pin(sample),earlier=pin(other),source="match",
                        n=52721688,trained=a,parent="p",single="checked"))
    d=total(fits,steps,runs,items,prior)
    r,=d["gate"]
    assert r["screen"]==1 and r["gain"]==12
    assert all(g["joint"]==(12 if g["arm"]=="vary"else 0)for g in d["groups"])
    for s in d["comparison"]:
        assert s["spoiled"]==0 and s["repaired"]==((12 if s["panel"]=="joint"else 24)if s["arm"]=="vary"else 0)
    print("FOUNDRY",len(cases),"branches and component, early speech, preservation, paired tests passed")


if __name__=="__main__":check()
