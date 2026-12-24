"""FLYSWAP. Independently reconstruct every tested permutation from public event pairs."""
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

ARMS=("local","scramble","broad","cut","slots","gru5","gru49")
PANELS=("known","transfer","blank","six","one","imagine")
PAIRS=list(combinations(range(6),2))
HIDDEN={(0,1),(2,4),(3,5)}


def answer(index,changes):
    items=list(range(6))
    for value in changes:
        if value<15:
            a,b=PAIRS[value]
            items[a],items[b]=items[b],items[a]
    return items.index(index)


def group(t):
    cases=defaultdict(list)
    for z in t["events"]:
        s=z["schedule"]
        assert s in PANELS and z["j"]==len(cases[s])
        event=[int(v) for v in z["pairs"][1:].split("_")]
        assert all(0<=v<30 for v in event)
        assert len(event)==(6 if s=="six" else 1 if s in ("one","imagine") else 3)
        if s not in ("one","imagine"):
            assert sum(PAIRS[v%15] in HIDDEN for v in event)==int(s!="known")
            assert sum(v>=15 for v in event)==1
        cases[s].append(event)
    assert cases["transfer"]==cases["blank"]
    for panel,deck in cases.items():
        if panel not in ("one","imagine"):
            assert len(set(map(tuple,deck)))==len(deck)==256
            for a,b in zip(deck[::2],deck[1::2]):
                assert sorted(a)==sorted(b)
                assert sum(answer(i,a)!=answer(i,b) for i in range(6))==3
        else:assert len(deck)==15
    seen=set()
    courses=defaultdict(set)
    for x in t["fits"]:
        key=x["seed"],x["arm"]
        assert key not in seen and key[1] in ARMS and key[0] in (1,2,3)
        seen.add(key)
        assert x["n"]=={"slots":211,"gru49":10149}.get(x["arm"],346)
        courses[key[0]].add(x["course"])
        assert all(re.fullmatch("[0-9a-f]{64}",x[k]) for k in ("source","exam","replay","resumed","last","middle","first","endpoint"))
    assert all(len(x)==1 for x in courses.values())
    train=defaultdict(list)
    for v in t["steps"]:train[v["seed"],v["arm"]].append(v)
    assert set(train)==seen and all([v["step"] for v in u]==list(range(1,513)) for u in train.values())
    grouped={}
    allanswers={}
    for z in t["predictions"]:
        i,a,n,u=[z[k] for k in ("seed","arm","schedule","mode")]
        assert n in PANELS and (i,a) in seen
        assert u in (("normal","swap","cut","sham") if a=="local" else ("normal","swap"))
        assert (i,a,n,u) not in grouped
        deck=cases[n]
        pred=["abcdef".find(v) for v in z["answers"]]
        assert set(z["answers"])<=set("abcdefx") and len(pred)==len(deck)*6
        assert pred.count(-1)==z["tied"]
        truth=[]
        recall=[]
        hits=[0]*6
        donor=3 if u=="swap" else 0
        for event in deck:
            for id in range(6):
                start=(id+donor)%6
                recall.append(start)
                expected=answer(start,event)
                hits[expected]+=int(pred[len(truth)]==expected)
                truth.append(expected)
        correct=[p==q for p,q in zip(pred,truth)]
        first=sum(u==v for u,v in zip(recall,truth))
        def complete(w):
            return sum(all(correct[j:j+w]) for j in range(0,len(pred),w))
        one=n in ("one","imagine")
        allanswers[i,a,n,u]=pred
        changes=0 if one else sum(truth[j]!=truth[j+6] and correct[j] and correct[j+6]
                                   for start in range(0,len(pred),12) for j in range(start,start+6))
        row=dict(seed=i,arm=a,schedule=n,mode=u,n=len(pred),right=sum(correct),orders=complete(6),
                all=complete(6 if one else 12),joint=15 if one else 128,changed=changes,
                initial=first,**{"person"+str(j):v for j,v in enumerate(hits)})
        assert row["right"]==sum(hits)
        assert 0<=row["all"]<=row["joint"]
        t["panels"].append(row)
        grouped[i,a,n,u]=row
    for i,a in sorted(seen):
        for n in PANELS:
            assert all((i,a,n,z) in grouped for z in ("normal","swap"))
    for i in (1,2,3):
        if not all((i,a) in seen for a in ARMS):continue
        def count(a,p="transfer",m="normal",k="all"):
            return grouped[i,a,p,m][k]
        vals={a:count(a) for a in ARMS}
        local=vals["local"]
        earlier=count("local","known")
        paused=count("local","blank")
        longer=count("local","six")
        take=count("local","transfer","swap")
        cut=count("local","transfer","cut")
        active=count("local","one",k="right")
        idea=count("local","imagine",k="right")
        gap=max(float(v["gap"]) for v in t["predictions"] if v["seed"]==i and v["mode"]=="sham")
        same=all(allanswers[i,"local",n,"normal"]==allanswers[i,"local",n,"sham"] for n in PANELS)
        ahead=local-max(vals[a] for a in ARMS[1:-1])
        task=local>=96 and earlier>=96 and paused>=80 and longer>=64 and min(active,idea)>=85 and take>=96
        good=task and gap<=1e-4 and same and ahead>=16 and local-cut>=16 and local>=vals["gru49"]-6
        t["decisions"].append(dict(seed=i,**vals,known=earlier,blank=paused,six=longer,donor=take,
              severed=cut,real=active,imagined=idea,same=int(same),margin=ahead,task=int(task),passed=int(good)))


def check():
    t=defaultdict(list)
    for k in ("fits","events","steps","predictions"):t[k]=list(table("flyswap",k))
    group(t)
    for k in ("panels","decisions"):assert list(table("flyswap",k))==t[k]
    print("FLYSWAP",len(t["fits"]),t["decisions"])


if __name__=="__main__":check()
