"""WORKLIGHT. Cross the requested purpose, status prefix and tool reference in one frozen author."""
import sys,functools
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterpoint_cases as cp
from promptbook_cases import COMMAND,CUES,HOLD,pattern,pin

ARMS=("direct","status","owner","working")
BRANCH=("old0","old1","new0","new1","change","cancel")
ROOT="v2worklight28"


@functools.lru_cache(None)
def deck():
    examples=[]
    for j,(tools,needs)in enumerate(cp.FAMILIES):
        for a in ARMS:
            for s,t in enumerate(tools):
                trial=cp.deck()[6*j+s]
                opening,reference,roles,more=trial[6:]
                assert t==roles[0][0] and tools[1-s]==roles[1][0]
                status=reference.split("Write a short story")[0]
                lead=COMMAND.replace("~",t)
                old=[CUES[t][k][1]for k in (j%3,(j+1)%3)]
                if a=="direct":status=""
                head=status+lead+"Make it about "
                end="."
                if a in ("owner","working"):
                    ref=t if a=="owner"else"working tool"
                    head=status+"Write a short story where the owner of the "+ref+" helps with "
                    end=". Use their name and location."
                for b,goal in zip(BRANCH,(*old,*needs,old[1],old[0]),strict=True):
                    line=head+goal+end
                    if b=="change":line=head+old[0]+end+" Use "+old[1]+" instead."
                    if b=="cancel":line+=HOLD
                    examples.append((a,j,s,b,goal,roles,opening,line,more))
    return tuple(examples)


def audit():
    rows=deck()
    assert len(rows)==192
    assert all(len(set(r[6]for r in rows[12*k:12*k+12]))==1 for k in range(16))
    assert len(set(r[7]for r in rows))==len(rows)
    assert len(set(r[6]for r in rows))==4
    part={(a,j,s,b):r for r in rows for a,j,s,b in [r[:4]]}
    shared=0
    for a,j,s,b,goal,roles,f,t,h in rows:
        assert all(x not in t and y not in t for _,x,y in roles)
        assert all(len(pattern.findall(u))<=52 for u in (f,t,h)),t
        q=part["direct",j,s,b]
        assert (goal,roles,f,h)==(*q[4:7],q[8])
        if a=="status":assert t.endswith(q[7])
        if a=="working":
            assert part["owner",j,s,b][7].replace("owner of the "+roles[0][0]+" helps","owner of the working tool helps")==t
            if b.startswith("new"):
                assert Counter(t.split())==Counter(part[a,j,1-s,b][7].split())
                assert (f,t,roles,h)==cp.deck()[6*j+int(b[-1])*2+s][6:]
                shared+=1
        if b=="cancel":assert t==part[a,j,s,"old0"][7]+HOLD
    assert shared==16
    return pin(rows)


if __name__=="__main__":print(audit())
