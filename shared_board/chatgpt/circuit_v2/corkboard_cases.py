"""CORKBOARD. Exchange only the clauses, never the facts or scoring target."""
from pathlib import Path
import sys,random
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_cases as w
from wordbridge_cases import a,pin,ARMS,FIT

PART=("subject","task","condition","withdraw")
SEEDS=(1,2,3)


def blocks(j,noun,more):
    def draw(novel):
        r=random.Random(9817073+37*j+2923*more)
        if novel:
            return (w.NEW_LEAD[j%8],(r.choice(w.NEW_ECHO),r.choice(w.NEW_END)),
                    r.choice(w.NEW_KNOWN),r.choice(w.NEW_STOP))
        n=j%16
        return (w.LEAD[n][(j//16+more+n//2)%2],(w.ECHO[w.tail(r,n,True)],w.END[w.tail(r,n,True)]),
                r.choice(w.KNOWN),r.choice(w.STOP))
    terms=draw(False),draw(True)
    out=[]
    for h in range(16):
        x,(left,right),y,z=[terms[h>>k&1][k]for k in range(4)]
        q=w.pair(noun,x,left,right,y,z)
        assert all(0<=a.position(s,noun)<52 and len(a.WORD.findall(s))<=52 for s in q)
        out.append(q)
    assert len(set(out))==16
    assert len({x[:2]for x in out})==8
    return out


@lru_cache(None)
def deck():
    table=[[],[],[],[]]
    for name,j,d,noun,worlds,msg in w.deck():
        bits=blocks(j,noun,d>2)
        assert msg==bits[15*int(name.endswith("_new"))]
        table[d-1].append((name,j,d,noun,worlds,bits))
    for row in table:
        assert len(row)==48 and len({pin(x[4])for x in row})==24
        for j in range(0,48,24):
            assert len({a[0]for a in row[j:j+24]})==1
        assert all(not s[0].endswith("_new")and s[0]+"_new"==t[0]and s[1:]==t[1:]
                   for s,t in zip(row[:24],row[24:],strict=True))
    return table


if __name__=="__main__":print(pin(deck()),sum(len(r)//2 for r in deck()),"distinct groups")
