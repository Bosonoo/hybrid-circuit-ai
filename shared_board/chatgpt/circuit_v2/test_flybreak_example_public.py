"""Descriptive FLYBREAK recount. No new success criterion or action in the model."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flybreak_public import table,plans,move,OP,LOOK


def tally():
    events=plans()
    counts=Counter()
    seen=set()
    for r in table("flybreak","traces"):
        if r["arm"]!="local":continue
        i,j=r["seed"],r["j"]
        assert (i,j)not in seen
        seen.add((i,j))
        v=events[j//6]
        actual="".join(LOOK[move(j%6,v[:n])]for n in range(len(v)+1))
        route=r["route"][1:]
        if route[:-1]!=actual[:-1]or route[-1]==actual[-1]or v[-1]>=15:continue
        pair=OP[v[-1]]
        if LOOK.find(actual[-1])in pair:continue
        counts[i,"failure"]+=1
        counts[i,"involved"]+=int(LOOK.find(route[-1])in pair)
        counts[i,"entry"]+=int(r["end"][2]==actual[-1])
        if (i,j)==(1,18):
            assert v[-3:]==(10,24,3)and actual[-4:]=="eccc"and route[-4:]=="ecca"
            assert tuple(OP[n%15]for n in v[-3:])==((2,4),(2,3),(0,4))
            assert r["end"]=="paccfcc"
            counts["example"]+=1
    assert len(seen)==2304 and counts["example"]==1
    return [tuple(counts[i,k]for k in ("failure","involved","entry"))for i in (1,2,3)]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    stats=tally()
    assert stats==[(21,21,21),(6,6,6),(18,18,18)]
    print("FLYBREAK last unrelated, chose involved, re-entry right",stats)
