"""CREWCALL. Rebuild response and counterfactual scores from synthetic codes alone."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crewcall_cases as c
from test_propername_public import table

SOURCE=("pilots","snapshots","attempts","fits","steps","cases")
OUTPUT=("panels","results","comparisons","decisions")


def fixture():
    assert tuple(c.check())==c.EXPECTED
    for sets in (c.deck(),c.deck(True)):
        for rows in sets:
            solution=[c.serial(y+(c.END,)*(4-len(y)))for x,y in rows]
            scores=c.tally(rows,solution)
            assert scores["hit"]==len(rows)and scores["swap"]==len(rows)//2
            assert scores["stuck"]==0 and scores["different"]==0
            assert scores["groups"]==len(rows)//16 and scores["both"]==len(rows)//2
            swapped=[solution[j^4]for j in range(len(solution))]
            assert not c.tally(rows,swapped)["hit"]
            ties=[c.serial((33,c.END,c.END,c.END))]*len(rows)
            assert c.tally(rows,ties)["ties"]==len(rows)and not c.tally(rows,ties)["hit"]
            wrong=[c.serial((*y[:-1],c.END-1,c.END-1,c.END-1)[:4])for x,y in rows]
            assert not c.tally(rows,wrong)["hit"]


def check(t):
    fixture()
    key=lambda z:(z["seed"],z["arm"])
    snapshots=defaultdict(list)
    for r in t["snapshots"]:snapshots[key(r)].append(r["step"])
    pilots={}
    for x in t["pilots"]:
        assert x["seed"]==1 and x["arm"]in ("rc","gru")and float(x["gap"])<=1.e-5
        assert int(float(x["estimate"])<=7200)==x["allow"] and len(x["receipt"])==64
        pilots[x["arm"]]=x
    attempts={}
    for a in t["attempts"]:
        k=key(a)
        assert k not in attempts
        attempts[k]=a
        group=snapshots[k]
        assert tuple(group)==c.SAVES[:len(group)]and group[-1]==a["at"]
        assert a["verified"]<=a["examined"]<=a["finished"]
        if a["finished"]:assert a["at"]==32000
    steps=defaultdict(list)
    cases=defaultdict(list)
    for x in t["steps"]:steps[key(x)].append(x)
    for x in t["cases"]:cases[key(x),x["split"]].append(x)
    plain,opposite=c.deck(),c.deck(True)
    starts={}
    full={}
    decks={}
    for f in t["fits"]:
        k=key(f)
        i,a=k
        alt=a in ("gru","plain")
        assert i in (1,2,3)and a in c.ARM and k not in full
        assert attempts[k]["verified"] and f["resume"]==10 and float(f["gap"])<=1.e-5
        assert f["params"]==(21920 if alt else 21664) and f["state"]==(64 if alt else 128)
        assert f["batch"]==288 and f["labels"]==864 and f["steps"]==c.N
        assert float(f["rate"])==.003 and float(f["clip"])==1.
        assert float(f["decay"])==(0 if a in ("plain","raw")else .2)
        assert f["alphabet"]==c.seal(c.WORDS)and f["deck"]==c.seal(c.EXPECTED)
        assert starts.setdefault((i,alt),f["net"])==f["net"]
        pilot=pilots["gru"if alt else "rc"]
        assert f["pilot"]==pilot["receipt"]and pilot["allow"]and f["script"]==pilot["script"]
        values=opposite if a=="shuffled" else plain
        assert c.seal(values[0])==f["train"]
        tag=dict(seed=i,arm=a)
        curves=steps[k]
        for v in curves:
            for j,name in enumerate(c.SPLITS[:2]):
                assert v[name]==v[name+"_who"]+v[name+"_scene"]
                assert v[name+"_both"]<=min(v[name+"_who"],v[name+"_scene"])<=len(values[j])//2
                assert 8*v[name+"_groups"]<=v[name+"_both"]
            assert -1<=v["floor"]<=288
        totals={}
        for name,rows in zip(c.SPLITS,values,strict=True):
            pos=cases[k,name]
            assert [q["case"]for q in pos]==list(range(len(rows)))
            path=[q["value"]for q in pos]
            scores=c.tally(rows,path)
            if name in c.SPLITS[:2]:
                assert c.seal(path)==curves[-1][name+"_path"]
                for field in ("who","scene","both","groups"):
                    assert curves[-1][name+"_"+field]==scores[field]
                assert scores["hit"]==curves[-1][name]
            totals[name]=scores
            t["panels"].append(dict(**tag,split=name,**scores))
        end=c.marks(curves,totals)
        full[k]=end
        decks[k]=totals
        t["results"].append(dict(**tag,**end))
    assert set(full)==set(steps)=={k for k,v in attempts.items()if v["verified"]}
    assert set(cases)=={(k,s)for k in full for s in c.SPLITS}
    for a in c.ARM:
        subset=[(i,a)for i in (1,2,3)if (i,a)in full]
        if len(subset)<3:continue
        controls={"rc":("raw","shuffled"),"gru":("plain",)}.get(a,())
        margins=[]
        for b in controls:
            for i,_ in subset:
                if (i,b)not in full:continue
                for split in c.SPLITS[2:]:
                    v=decks[i,a][split]
                    u=decks[i,b][split]
                    delta=v["hit"]-u["hit"]
                    assert u["den"]==v["den"]==216
                    good=int(5*delta>=432)
                    margins.append(good)
                    t["comparisons"].append(dict(arm=a,seed=i,control=b,split=split,
                                                  change=delta,met=good))
        passed=sum(full[z]["passed"]for z in subset)
        ready=bool(controls and len(margins)==6*len(controls))
        t["decisions"].append(dict(arm=a,delayed=sum(full[z]["late"]for z in subset),
            transferred=sum(full[z]["transferred"]for z in subset),passes=passed,
            full=int(passed==3),controls=int(ready),advantage=int(ready and all(margins)and passed==3)))


if __name__=="__main__":
    assert not sys.flags.optimize
    data=defaultdict(list)
    for name in SOURCE:data[name]=list(table("crewcall",name))
    assert data["pilots"]
    check(data)
    for name in OUTPUT:assert data[name]==list(table("crewcall",name)),name
    print("CREWCALL",len(data["fits"]),len(data["cases"]),data["decisions"])
