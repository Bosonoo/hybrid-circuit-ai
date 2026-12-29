"""A scoring-only ledger for each saved account and the words on its screen."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_cases as cases
import organist_exam as prior
import objection_cases as extra
from pendulum_cases import pin,EXAMS,TIMES,WORD
from organist_exam import target,before,trace,label

ARMS=("direct","plain","positive","signed","clock","turn","cut")
CLOCK=("clock","turn","cut")
COUNT=3456+3840+24*16*(4+4*2)


def interval(text,clock):
    if clock=="standard":return None
    # The pause starts at a visible quote terminator, even when the first
    # quote is the live one. Nothing here depends on the correct action.
    first=text.split('". ')
    assert len(first)==2
    return cases.delays(len(WORD.findall(text)),len(WORD.findall(first[0])),clock)


@lru_cache(maxsize=72)
def schedule(i,j):
    plan=[("base",p,n,k,t,y,s,"standard")for p,n,k,t,y,s in prior.schedule(i,j)]
    n=trace.key(i)[2*j]["early"]
    plan.extend(("reuse",f,n,k,t,y,s,"standard")for k,f,t,y,s in extra.block(i,j))
    for e,p in enumerate(EXAMS):
        for k,(text,y,site,anchor)in enumerate(cases.block(i,j,p)):
            for mode in (TIMES if e<2 else TIMES[:1]):
                dt=interval(text,mode)
                if mode=="pause":
                    assert dt.index(8.)==anchor and dt.count(8.)==1
                plan.append(("decision",p,n,k,text,y,site,mode))
    assert len({(g,p,n,k,c)for g,p,n,k,*_,c in plan})==len(plan)
    return tuple(plan)


@lru_cache(maxsize=3)
def audit(i):
    schedules=[schedule(i,j)for j in range(24)]
    assert sum(map(len,schedules))==COUNT==11904
    return pin(dict(previous=prior.audit(i),added=extra.audit(i),all=schedules))


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
