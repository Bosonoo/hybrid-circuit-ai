"""GROVE. Replay every practice/transfer grade from coded choices. No torch."""
import sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grove_cases as c
from test_propername_public import table
INPUT=("attempts","snapshots","fits","series")
OUTPUT=("results","rises","decisions")


def check(t):
    assert c.seal(c.deck())=="6f81de0999d4a6dbe91d492da9d525c564a23df97d8d076dd6227407149950ae"
    def key(z):return z["arm"],z["seed"]
    snap=defaultdict(dict)
    by=defaultdict(list)
    for v in t["snapshots"]:
        assert v["step"]in (100,2000,4000,6000,8000) and v["step"]not in snap[key(v)]
        snap[key(v)][v["step"]]=v["net"]
    for r in t["series"]:by[key(r)].append(r)
    present={key(v):v for v in t["attempts"]}
    assert set(present)==set(snap) and len(present)==len(t["attempts"])
    assert {k for k,q in present.items()if q["checked"]}==set(by)
    control={}
    prev={}
    results={}
    def recover(q,split,gold):
        text=q[split+"_answers"].replace(".","")
        assert len(text)==len(gold) and c.code([c.SYMBOLS.index(v)for v in text])==q[split+"_answers"]
        correct=[int(u==c.SYMBOLS[k])for u,k in zip(text,gold,strict=True)]
        assert sum(correct)==q[split]and text.count("x")==q[split+"_ties"]
        assert 0<=float(q[split+"_prob"])<=1 and 0<=float(q[split+"_nll"])
        assert 0<=float(q[split+"_entropy"])<=math.log(23)+1.e-10
        return correct
    for s in t["fits"]:
        a,i=k=key(s)
        assert k in by and k not in results and i in (1,2,3)and a in c.MODES
        z=by[k]
        targets=c.labels(a)
        assert len(z)==321 and s["train"]==c.seal(targets[0]) and s["deck"]==c.seal(c.deck())
        assert s["first"]==control.setdefault((i,s["model"]),s["first"])==z[0]["model"]
        assert s["embedding"]==prev.setdefault(i,s["embedding"])
        assert s["parameters"]==(22144 if s["model"]=="rc"else 22400)
        assert s["states"]==(128 if s["model"]=="rc"else 64)
        assert s["total"]==8000 and float(s["decay"])==(.2 if a in ("rc","gru","shuffled")else 0.)
        assert float(s["lr"])==.003 and s["batch"]==300 and len(snap[k])==5
        earlier=None
        for p,r in enumerate(z):
            j=r["step"]
            assert j==25*p
            if j in snap[k]:assert r["model"]==snap[k][j]
            recover(r,"practice",targets[0])
            later=recover(r,"monitor",targets[1])
            if earlier is not None:
                diff=[x-y for x,y in zip(later,earlier,strict=True)]
                t["rises"].append(dict(arm=a,seed=i,step=j,repairs=diff.count(1),spoils=diff.count(-1),delta=sum(diff)))
            earlier=later
        recover(s,"reserved",targets[2])
        result=c.measure(z,s["reserved"])
        results[k]=result
        t["results"].append(dict(arm=a,seed=i,**result))
    assert set(by)==set(results)
    for a in c.MODES:
        rows=[results[a,i]for i in (1,2,3)if (a,i)in results]
        if len(rows)!=3:continue
        controls=[results["shuffled",i]for i in (1,2,3)if ("shuffled",i)in results]
        stable=sum(q["delayed"]for q in rows)
        safe=int(all(q["reserved"]*10<9*114 for q in controls))if len(controls)==3 else -1
        t["decisions"].append(dict(arm=a,mastered=sum(q["mastery"]>=0 for q in rows),
             mid=sum(q["reserved"]>=57 for q in rows),arrived=sum(q["robust"]for q in rows),
             late=stable,sharp=sum(q["sharp"]for q in rows),shuffled_clear=safe,
             reliable=int(stable==3 and safe==1 and a!="shuffled")))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in INPUT:t[k]=list(table("grove",k))
    check(t)
    assert t["attempts"]
    for k in OUTPUT:assert list(table("grove",k))==t[k],k
    print("GROVE",len(t["attempts"]),len(t["fits"]),t["decisions"])
