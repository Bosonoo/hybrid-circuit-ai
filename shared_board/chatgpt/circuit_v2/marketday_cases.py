"""MARKETDAY. Exchange effect families independently of the two visible devices."""
from pathlib import Path
import sys,random,itertools,re
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import (FRESH,OBJECTS,EVENTS,deck as old,account,choose,pin,pattern)

WORLDS=("familiar","cross")
TURNS=("ask","direct","return","cancel")


@lru_cache(None)
def deck():
    rng=random.Random(28391803)
    allcards={k:[]for k in WORLDS}
    for g in range(12):
        a=g%4
        tools=FRESH[a]
        opening,people=account(rng,tools,True)
        origin=opening[0][0]
        knobs=choose(rng,True)
        head,swap,ask,_,word,story,_,_,negative,_,phrase,end=knobs
        order=(g+g//4)%2
        for w in WORLDS:
            fx=FRESH[a if w=="familiar"else (a+g//4+1)%4]
            for flip,goal in itertools.product(range(2),repeat=2):
                roles=(people[goal^flip],people[1^goal^flip])
                def row(n):
                    action=OBJECTS[tools[n]]
                    return swap.replace("~",action).replace("@",EVENTS[fx[n^flip]].result)
                opening0=" ".join((head,row(order),row(1-order)))
                objective=ask.replace("@",EVENTS[fx[goal]].request[phrase])
                command=objective+" "+story
                lines=dict(ask=opening0+" "+objective+" "+word,direct=opening0+" "+command,
                          **{"return":command,"cancel":command+negative})
                later="Where is the "+roles[1][0]+" now? Answer with just the place."
                allcards[w].append((g,flip,goal,order,tools,fx,origin,roles,later,lines))
    return {k:tuple(v)for k,v in allcards.items()}


def validate():
    d=deck()
    def bag(line):return Counter(pattern.findall(line.lower()))
    assert len(FRESH)==4 and all(len(v)==48 for v in d.values())
    older={z[5]for z in old()}
    pairset=set()
    for w in WORLDS:
        data=d[w]
        openings=set()
        for j,z in enumerate(data):
            g,f,t,r,tools,fx,origin,roles,later,cmd=z
            assert (g,f,t)==(j//4,(j//2)%2,j%2)
            assert origin not in older
            assert roles[0][0]==OBJECTS[tools[t^f]]and roles[1][0]==OBJECTS[tools[1^t^f]]
            assert (tools==fx)==(w=="familiar")and (w!="cross"or not set(tools)&set(fx))
            assert origin==data[j^2][6]==data[j^1][6]and roles==data[j^2][7][::-1]
            assert later==d[WORLDS[0]][j][8]
            assert (origin,roles)==d[WORLDS[0]][j][6:8]
            assert len(set(cmd))==4 and tuple(cmd)==TURNS
            assert cmd["cancel"].startswith(cmd["return"])and cmd["direct"].endswith(cmd["return"])
            for v in (origin,later,*cmd.values()):assert 1<=len(pattern.findall(v))<=52
            for k in ("ask","direct"):
                swap=data[j^2][9][k]
                assert cmd[k]!=swap and bag(cmd[k])==bag(swap)
            for k in ("return","cancel"):
                assert cmd[k]==data[j^2][9][k]and cmd[k]!=data[j^1][9][k]
            openings.add(origin)
            if w=="cross":pairset.add((tools,fx))
        assert len(openings)==12
    assert len(pairset)==12
    return pin(d)


if __name__=="__main__":print(validate())
