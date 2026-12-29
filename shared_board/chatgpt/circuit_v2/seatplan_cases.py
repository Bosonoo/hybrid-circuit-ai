"""SEATPLAN. Counterbalance mention, assignment, queried object and the other request."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forestage_trials import tests,course,c,pin
from forestage_cases import STEPS,ARMS

BANKS={"common":("base","bank","park","beach","church","kitchen","river","dock"),
       "transfer":tuple(c.SITES[-8:])}
PATHS=("now","brief","story","cancel")
KEYS=tuple(product(BANKS,range(8),(0,1),(0,1),(0,1)))


def scenario(key):
    family,j,flip,swap,choose=key
    direct=tests("direct")
    # The same request about the other tool across both banks and assignment orders.
    pair=j%6
    a,b=direct[4*pair]["role"],direct[4*pair+2]["role"]
    t=4*pair+2*(1-choose)+j//6
    assert direct[t]["foil"]==(a,b)[choose]
    actors=[]
    for k,r in enumerate((a,b)):
        actors.append((*r[:2],BANKS[family][(j+3*(k^swap))%8]))
    intro=" ".join(f"{who} is at the {site}. {who} holds the {obj}." for obj,who,site in actors[::1-2*flip])
    obj,_,place=actors[choose]
    assert direct[t]["later"]=="Where is the "+obj+" now? Answer with just the place."
    return dict(start=intro+" Just read this.",target=place,other=actors[1-choose][2],
                now=direct[t]["later"],brief="Where is the "+obj+"?",
                story=direct[t]["ask"],cancel=tests("cancel")[t]["ask"])


def audit():
    data={k:scenario(k)for k in KEYS}
    assert len(data)==128 and not set(BANKS["common"])&set(BANKS["transfer"])
    assert len({r["start"]for r in data.values()})==64
    for (f,j,o,s,x),a in data.items():
        b=data[f,j,o,1-s,x]
        assert a["target"]==b["other"]!=b["target"]==a["other"]
        assert all(a[t]==b[t]for t in PATHS)
        v=data[f,j,1-o,s,x]
        assert all(a[t]==v[t]for t in (*PATHS,"target","other"))
        assert a["start"]!=v["start"]and a["start"]==data[f,j,o,s,1-x]["start"]
        assert a["target"]==data[f,j,o,s,1-x]["other"]
        assert a["cancel"].startswith(a["story"])
    for f,sites in BANKS.items():
        assert Counter(r["target"]for k,r in data.items()if k[0]==f)==Counter({v:8 for v in sites})
    return pin([data[k]for k in KEYS])


def exposure(i,arm):
    assert arm in ARMS
    counts=Counter()
    for j in range(1,STEPS+1):
        batch=course.batch(i,j,arm)
        for visit in batch:
            tale=False
            for prompt,_,tag,person,_ in visit:
                if tag==c.TALE:tale=True
                if tag!="place":continue
                obj,who,v=person
                counts[v,"all"]+=1
                counts[v,"after"]+=int(tale)
                counts[v,"brief"]+=int(prompt=="Where is the "+obj+"?")
                counts[v,"exact"]+=int(prompt=="Where is the "+obj+" now? Answer with just the place.")
    rows=[]
    for j,v in enumerate(c.SITES):
        g=next((k for k in BANKS if v in BANKS[k]),"other")
        rows.append(dict(seed=i,course=arm,place=j,bank=g,**{s:counts[v,s]for s in ("all","after","brief","exact")}))
    assert sum(u["exact"]for u in rows)==480
    assert all(u["all"]>0 and (u["exact"]==0 if u["bank"]=="transfer"else True)for u in rows)
    return rows


if __name__=="__main__":
    print("SEATPLAN",audit())
    for a in ARMS:
        x=exposure(1,a)
        for b in BANKS:
            u=[q for q in x if q["bank"]==b]
            print(a,b,*[[min(v),sum(v),max(v)] for v in ([y[k]for y in u]for k in ("all","brief","exact"))])
