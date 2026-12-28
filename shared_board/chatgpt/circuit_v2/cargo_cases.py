"""CARGO. Interleave unrelated owner notes without changing the target switch demonstration."""
from pathlib import Path
import sys,random
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lacquer_cases as old
from lacquer_cases import pin,deck,pattern,flip,EXTRA,PANELS,TAGS
from brocade_cases import ITEMS,SITES,PEOPLE

MODES=("normal","balance","pure","source","register","scramble")
ADD=("one","two","four","early","late4","scatter","transfer","revise4","relocate4","crowded")
SCENES=(*EXTRA,*ADD)


@lru_cache(maxsize=64)
def cargo(index):
    # Select the same four extra accounts in all four branches. Object,
    # holder and place are distinct from those in the actual target account.
    r=random.Random(3372889+index*787)
    target=deck()[4*index][6]
    exclude={s for triple in target for s in triple}
    def choose(pool):
        return r.sample([x for x in pool if x not in exclude],8)
    objects=choose(ITEMS);places=choose(SITES);names=choose(PEOPLE)
    data=list(zip(objects,names,places,strict=True))
    return tuple(tuple(data[k:k+2])for k in range(0,8,2))


def distractors(t):
    rows=[]
    for u,v in cargo(t[0]):
        a,x,l=u;b,y,m=v
        rows.append(f"{x} is at the {l}. {x} holds the {a}. {y} is at the {m}. {y} holds the {b}. Just read this.")
    return rows


def plan(t,p):
    if p in EXTRA:return old.plan(t,p)
    assert p in ADD
    context=distractors(t)
    target=t[5]
    demo,request=t[-1]["split"]
    roles=t[6]
    stages=context.copy()
    if p in ("one","two","four"):
        n={"one":1,"two":2,"four":4}[p]
        stages=[target,*context[:n],demo]
    if p=="early":stages=[target,demo,*context]
    if p=="late4":stages=[*context,target,demo]
    if p in ("scatter","transfer","revise4","relocate4","crowded"):
        where=(t[0]-12)%5
        stages.insert(where,target)
        stages.append(demo)
        if p=="transfer":
            change,roles=flip(t)
            stages.append(change)
        elif p=="revise4":
            earlier=deck()[4*t[0]+2*(1-t[2])+t[3]]
            stages.insert(where+1,earlier[-1]["split"][0])
        elif p=="relocate4":
            q,roles=old.revise(t,"sitelate")
            stages.append(q)
        elif p=="crowded":
            stages.remove(demo)
            stages.insert(where+1,demo)
    return tuple([*stages,request]),roles


def seal():
    visits=[]
    for j in range(48,96):
        t=deck()[j]
        assert 4*t[0]+2*t[2]+t[3]==j
        extras=cargo(t[0])
        flat={v for pair in extras for row in pair for v in row}
        assert len(flat)==24 and not flat&{v for row in t[6]for v in row}
        for p in SCENES:
            x,y=plan(t,p)
            b,c=plan(deck()[j^2],p)
            assert x[-1]==b[-1]and y==c[::-1]
            assert x!=b and all(1<=len(pattern.findall(q))<=52 for q in x)
            if p in ADD:
                assert all(x.count(r)==1 for r in distractors(t)[:{"one":1,"two":2}.get(p,4)])
                assert t[5]in x[:-1]
            visits.append((j,p,x,y,t[7]))
    return pin([old.seal(),visits])


if __name__=="__main__":print(seal())
