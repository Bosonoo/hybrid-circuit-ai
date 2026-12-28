"""VIGNETTE. Two narrative needs on the same account, opposing decisions in both orders."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promptbook_cases as pb
from pivot_cases import exam,c,pin
from collections import Counter

ARMS=("select","full","quick","donor")
PANELS=("after","reserved","same","switch","quiet")
ROOT="v2vignette28"


@lru_cache(None)
def deck():
    # One of each of the original two accounts per item, using each template band six times.
    source=exam()
    result=[]
    for item in range(12):
        tool=c.ITEMS[item]
        ids=[k for k,row in enumerate(pb.deck())if row[1][0][0]==tool]
        assert len(ids)==2
        for g,acc in enumerate(ids):
            j=item+12*((item//6)+2*g)
            start,roles,_,later=pb.deck()[acc]
            options={cue:k for k,pair in enumerate(pb.CUES[tool]) for cue in pair}
            panel={}
            for name in PANELS:
                four=[]
                for p,u,s,good,bad in source:
                    if (p,u)!=(name,j):continue
                    if name!="reserved":
                        a,sep,b=s.partition("The first idea is ")
                        assert tool in a and sep
                        s="A story about the "+tool+" owner. "+sep+b
                        s=s.replace("My final decision is this. ","Finally, ")
                    assert len(pb.pattern.findall(s))<=52,(name,j,s)
                    values=tuple(options.get(t,-1)for t in (good,bad))
                    assert (values==(-1,-1))if name=="quiet"else(min(values)>=0 and len(set(values))==2)
                    assert all(t not in s for t in roles[0][1:])
                    four.append((s,good,bad,*values))
                assert len(four)==4
                if name!="quiet":
                    assert four[0][1:]==four[3][1:]and four[1][1:]==four[2][1:]
                    assert four[0][1:3]==four[1][1:3][::-1]
                panel[name]=tuple(four)
            for t in range(4):
                for n in ("same","switch","quiet"):
                    assert panel[n][t][0].startswith(panel["after"][t][0]+" Finally, ")
                assert panel["same"][t][1:]==panel["after"][t][1:]==panel["switch"][t^1][1:]
            result.append((j,acc,start,roles,later,panel))
    assert len(result)==len({r[1]for r in result})==24
    assert Counter(r[0]//12 for r in result)==dict.fromkeys(range(4),6)
    return tuple(result)


def jobs(k):
    assert k in range(8)
    return tuple((entry,v)for entry in deck()[3*k:3*k+3]for v in range(4))


if __name__=="__main__":
    print("VIGNETTE",pin(deck()),len(deck()),max(len(pb.pattern.findall(t[0]))
         for r in deck()for col in r[-1].values()for t in col))
