"""CUEPOST. Practice command types and held comparisons. No output words enter the circuit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_cases as c
import threader2_cases as old
import promptbook_cases as earlier
import tailgate_cases as extra
from foundry_cases import POINT,WRITE,deck,pin

TRIALS=("ask","act","quiet")
FORMS=("direct","new","forward","backward")
AFTER=(("Give its name only.","Tell me a tale of that person."),
       ("What do they press? One word.","Tell what happened in the town."),
       ("Just tell me which switch to touch.","Give me a story about it."))


def course(i,j):
    rows=c.sample(i,j,"guide")
    turns=c.world.batch(i,j,"vary")
    out=[]
    for n,(v,k,_,_,_)in enumerate(rows):
        if n>=4:
            assert k==0
            out.append((v,-1))
            continue
        q,reply,task,_,_=turns[n][1]
        assert q==v
        category=2 if reply=="~"else 1 if not reply else 0
        assert category=={c.world.c.CANCEL:1,c.world.c.TALE:0,"tool":2}[task]
        assert k==(2 if category==1 else 1)
        out.append((v,category))
    return tuple(out)


def mode(z,kind,f,j):
    p=z[-1]["ask"if kind==2 else "act"][0]
    if f=="direct":return p
    end,=[v for v in (POINT if kind==2 else WRITE)if p.endswith(" "+v)]
    start=p[:-len(end)]
    if f=="new":return start+AFTER[j//4%3][int(kind==0)]
    n=j//4%3
    a,b=(POINT[n],WRITE[n])if kind==2 else(WRITE[n],POINT[n])
    if f=="forward":return start+"Ignore this. "+b+" Instead do this. "+a
    assert f=="backward"
    return start+"Do this. "+a+" Ignore this. "+b


def packets():
    for n,z in enumerate(deck()):
        for p in TRIALS:
            yield p,n,z[-1][p][0],dict(ask=2,act=0,quiet=1)[p],-1
    for j,z in enumerate(deck()[48:]):
        for k in FORMS[1:]:
            for role in (2,0):
                yield k+str(role),j,mode(z,role,k,j),role,-1
    for k,j,ok,no in extra.cases():
        for t,v in enumerate((ok,no)):yield k+str(t),j,v,t,-1
    for n,(opening,_,group,last)in enumerate(earlier.deck()):
        for j,word in enumerate((opening,*(v for v,t in group),last)):
            yield "earlier",n*11+j,word,-1,-1


def evaluate(lex):
    previous=old.probe(lex)
    assert len(previous)==600
    return [*packets(),*(("threader",n,s,v,p)for n,(s,v,p)in enumerate(previous))]


def audit():
    from collections import Counter
    from loom_cell import Surface
    groups={}
    result=list(packets())
    assert len(result)==1224
    for p,n,line,role,t in result:
        assert max(len(x)for x,y in Surface.parse(line))<=80
        assert (p,n)not in groups
        groups[p,n]=line
    for k in ("forward","backward"):
        for n in range(48):
            a,b=[Counter(c.re.findall("[a-z]+",groups[k+str(r),n].lower()))for r in (2,0)]
            assert a==b
    return pin(result)


if __name__=="__main__":print(audit())
