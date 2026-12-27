"""VOUCH. Same owner question before and after changing only the introduced string."""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nameplate_cases as c
from nameplate_cases import SETS,PANELS,pin
MIRRORS=("replaced","reassigned")
ALL=(*PANELS,*MIRRORS)
METHODS=("word","competition","chain","oracle")


def case(d,p,j):
    if p in PANELS:return c.setup(d,p,j)
    assert p in MIRRORS
    familiar,other=(c.setup(d,k,j)for k in ("meaning","unknown"))
    n=familiar["first"]
    assert other["first"]==n
    a,b=familiar["label"],other["label"]
    assert familiar["lines"][:n]==other["lines"][:n]and a!=b
    assert familiar["lines"][n].replace(a,b)==other["lines"][n]
    lesson=familiar["lines"][:n]
    needle=re.compile(r"(?<![a-zA-Z])"+re.escape(a)+r"(?![a-zA-Z])")
    assert sum(len(needle.findall(line))for line in lesson)==1
    assert all(b not in line for line in lesson)
    changed=[needle.sub(b,line)for line in lesson]
    query=familiar if p=="replaced"else other
    return dict(query,lines=[*changed,*query["lines"][n:]],panel=p)


def data():
    return [case(d,p,j)for d in SETS for p in ALL for j in range(48)]


if __name__=="__main__":
    trials=data()
    print("VOUCH",len(trials),pin(trials),len({pin(q["lines"])for q in trials}))
    for q in trials:assert c.target(q)>0
