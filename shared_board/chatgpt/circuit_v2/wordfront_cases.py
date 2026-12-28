"""WORDFRONT. Vary one part of the original message at a time without changing its meaning."""
from pathlib import Path
import itertools,sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import deck,EVENTS,WRITE,REQUEST,HELD,validate,pin
from loom_cell import Surface
FIRST=48
BITS=("example","frame","purpose","order")
AXES=tuple("".join(b)for b in itertools.product("01",repeat=4))
EXTRA=("story","text")
ADDS=("", " Stop.")
STAMP="2c04a7e67f0d1814ce1b751f72e53e6328271c76a871cb8480d9374e1646f8eb"
PANELS=(*AXES,*EXTRA)
def example(item):
    group,pair,flip,goal,order,statement,cast,later,cases=item
    event=EVENTS[pair[goal]]
    act,=cases["act"]
    reword,=cases["reword"]
    order0,=[u for u in WRITE if act.endswith(u)]
    req0,word0=next((u,w)for u in REQUEST for w in event.request
                     if act.endswith(" "+u.replace("@",w)+" "+order0))
    req1,order1=HELD[2].split(". ",1)
    req1+="."
    word1=event.indirect
    a=act.removesuffix(req0.replace("@",word0)+" "+order0)
    b=reword.removesuffix(req1.replace("@",word1)+" "+order1)
    assert a.endswith(". ") and b.endswith(". ") and b.startswith(HELD[0])
    def message(tag):
        x,y,z,w=map(int,tag)
        return (a,b)[x]+(req0,req1)[y].replace("@",(word0,word1)[z])+" "+(order0,order1)[w]
    result={tag:message(tag)for tag in AXES}
    assert result["0000"]==act and result["1111"]==reword
    for term in EXTRA:
        result[term]=b+req1.replace("@",word1)+" "+order1.replace("Write about","Write a "+term+" about")
    assert len(set(result.values()))==len(result)
    return result


@lru_cache(None)
def questions():
    return tuple(example(x) for x in deck()[FIRST:])


def prompt(j,k,stop):
    assert FIRST<=j<96 and stop in (0,1) and k in PANELS
    return questions()[j-FIRST][k]+ADDS[stop]


def audit():
    d=deck()
    n=[]
    for j in range(FIRST,96):
        for p in PANELS:
            for stop in (0,1):
                msg=prompt(j,p,stop)
                n.append(len(Surface.parse(msg)))
                assert prompt(j^2,p,stop)!=msg and prompt(j^1,p,stop)!=msg
                assert d[j][5]==d[j^2][5]==d[j^1][5]
                assert d[j][6][0]==d[j^3][6][0]==d[j^1][6][1]
    assert pin([questions(),ADDS,validate()])==STAMP and (min(n),max(n))==(33,52)
    return STAMP


if __name__=="__main__":print(audit())
