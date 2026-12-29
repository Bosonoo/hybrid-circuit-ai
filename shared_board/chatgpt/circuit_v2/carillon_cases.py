"""Fresh role exchanges and ordered practice labels for CARILLON."""
from pathlib import Path
from functools import lru_cache
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treble_cases as previous
from treble_cases import (old,words,ensure,inventory,pin,DESIGN,CROSS,PAIRED,
                          option,line,quotes,labels,practice)

TRAIN=("double","lead","both")
ARMS=("source",*TRAIN)
PANELS=(*previous.PANELS,"carillon")
FAMILIES=("topic","different_voices","different_options")
QUESTIONS=("What did the kitten find at the farm?",
           "Tell me the name of the old ship.",
           "Please write a tale about a magic paintbrush.",
           "How did Jim fix the broken chair?")
FRAMES=(
    ("I no longer intend to","Now I have made this decision"),
    ("A reader suggested","I am making this request"),
    ("The words on the poster are","The words to act on are"),
    ("My brother voted for","My own vote is for"),
    ("I take back the words","I stand by the words"),
    ("I crossed out the instruction","I left you this instruction"))
FRESH=(("select {0} in place of {1}",old.PAIRS[0]),
       ("forget {1} and go with {0}",old.PAIRS[1]))


@lru_cache(None)
def paired(i,k,r):
    """Teacher on the two local contacts in their actual reading order."""
    out=[]
    for j,((s,y),p)in enumerate(zip(practice(i,k,r),labels(i,k,r),strict=True)):
        assert p in (1,2) and y==j%2
        a=y
        b=y^int(j>=8)
        template=old.prior.schedule(i)[k][j//2%4]
        _,_,u,v,_,_=template
        f=lambda t,d:option(old.LINKS[t[0]],old.PAIRS[t[1]],d)
        if r%2:u,v=v,u
        order=1 if p==1 else -1
        assert quotes(s)==(f(u,a),f(v,b))[::order]
        out.append((a,b)[::order])
    assert len(out)==16 and sum(x!=y for x,y in out)==8
    assert sum(x+y for x,y in out)==16
    return tuple(out)


@lru_cache(None)
def block(n):
    f,mark,match=CROSS[n]
    records=[]
    for j,m,t in DESIGN:
        frame=(old.prior.INTRO if m==0 else FRAMES)[f]
        pair=FRESH if m==2 else PAIRED
        records.append([line(QUESTIONS[j],frame,option(*pair[t],y),
                       option(*pair[1-t],y^int(match=="conflict")),order,mark=="comma")
                       for order,y in product((0,1),repeat=2)])
    return records


def prompts(p):
    if p!="carillon":return previous.prompts(p)
    return [z for n in range(24)for g in block(n)for z in g]


@lru_cache(None)
def audit(i):
    older=pin(previous.audit(i))
    trials=prompts("carillon")
    seen=sum((previous.prompts(p)for p in previous.PANELS),[])
    seen.extend(x for b in old.prior.old.base.teaching(i)for x,_ in b)
    xs=[(r,k)for r in range(2)for k in range(128)]
    seen.extend(q for r,k in xs for q,_ in practice(i,k,r))
    assert all(text.lower() not in s.lower()for text in QUESTIONS+sum(FRAMES,())for s in seen)
    assert len(set(trials))==len(trials)==2304
    assert not {words(x)for x in trials}.intersection(words(x)for x in seen)
    for x in trials:ensure(x)
    for j in range(24):
        for group in block(j):
            assert len({tuple(sorted(words(x)))for x in group})==1
    return dict(seed=i,parent=older,truth=pin([paired(i,k,r)for r,k in xs]),panel=inventory(trials))


if __name__=="__main__":
    for i in range(1,4):print(i,pin(audit(i)),flush=True)
