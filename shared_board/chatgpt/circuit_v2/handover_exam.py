"""Request lists and examiner-only annotations. A reader is given one string at a time."""
from pathlib import Path
import sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_cases as cases
from handover_cases import earlier,before,trace,WORD,pin,label,PANELS

# Within one account the names of both destinations come from the same
# relationship history. They are unavailable to the decision path.
@lru_cache(maxsize=24*3)
def schedule(i,j):
    first,last=trace.key(i)[2*j:2*j+2]
    assert first["words"]==last["words"]and first["length"]==1
    sites=[]
    for n,x in enumerate(before.deck(i)):
        if x["j"]!=j:continue
        for k,(kind,text)in enumerate(x["turns"]):
            if kind=="route":
                target=2 if x["scene"]=="near"else 3
                case=(first,last)[target-2]
                assert x["endpoint"]==case["words"][case["length"]]
                site=case["location"]
            else:
                target=int(kind in ("withdraw","account","facts"))
                site=-1
            sites.append(("history",n,k,text,target,site))
    assert j*4==sites[0][1]
    for k,row in enumerate(before.branches(i,j)):
        sites.append(("purpose",4*j,k,row[6],row[5],-1))
    for p,fn in ((PANELS,cases.block),(earlier.PANELS,earlier.block)):
        for name in p:
            for k,record in enumerate(fn(i,j,name)):
                sites.append((name,first["early"],k,*record))
    assert len(set(x[:3]for x in sites))==len(sites)
    for name,n,k,text,y,s in sites:
        if y>=2:
            assert WORD.findall(text)[s]==first["words"][0]
            assert label(text,y)!=label(text,5-y)
        else:assert s==-1
    return tuple(sites)


def target(i,j,y):
    if y<2:return "",0
    case=trace.key(i)[2*j+y-2]
    return case["words"][case["length"]],case["length"]


def audit(i):
    deck=[schedule(i,j)for j in range(24)]
    assert sum(map(len,deck))==3072
    return pin(deck)


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
