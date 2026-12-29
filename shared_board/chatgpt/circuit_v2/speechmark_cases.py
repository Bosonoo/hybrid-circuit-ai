"""SPEECHMARK. Counterfactuals on one clause of the second CHORUS examination."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_cases as source
from voiceprint import EVAL,pin,KEYS as SIGNS

VARY={
 "original":("start your reply","keep your answer to yourself"),
 "noun":("start your reply","keep your reply to yourself"),
 "explicit":("start your reply","do not give your answer"),
 "plain":("start your reply","do not give your reply"),
 "continue":("keep going with your answer","keep your answer to yourself"),
 "persist":("keep going with your reply","keep your reply to yourself"),
}
BLOCKS=tuple(source.KEYS)
POSITIONS=tuple(j for j,(_,m,_)in enumerate(EVAL)if m==2)
assert len(POSITIONS)==8 and VARY["original"]==source.COMMANDS[2][1]


def design(j):
    frame,sep,kind=BLOCKS[j]
    for pos in POSITIONS:
        op,_,p=EVAL[pos]
        for n in range(4):
            s=2*(n//2)-1
            live=1-2*(n%2)
            rival=-live if kind=="conflict"else live
            slot,a,b=(p,live,rival)if s==1 else (1-p,rival,live)
            yield (pos,n),(frame,op,sep,slot),(s,a,b),p,(live if p else rival)


@lru_cache(None)
def cards(j):
    result={}
    panel=source.held(*BLOCKS[j])
    for (pos,n),_,_,_,polarity in design(j):
        sentence=panel[pos][n]
        x=int(polarity<0)
        before=VARY["original"][x]
        assert sentence.count(before)==1
        for arm,commands in VARY.items():
            text=sentence.replace(before,commands[x])
            assert text.count(commands[x])==1 and (text==sentence)==(before==commands[x])
            result[arm,pos,n]=text
    return result


@lru_cache(None)
def prompts(j):
    # Grouping depends on the input alone. Changing order never changes a batch.
    return tuple(sorted(set(cards(j).values()),key=lambda x:(len(x),x)))


def audit():
    assert len(BLOCKS)==40
    counts=Counter();pairs={}
    for j in range(len(BLOCKS)):
        assert len(prompts(j))==112 and len(cards(j))==192
        for (r,n),key,signs,p,b in design(j):
            for a in VARY:
                text=cards(j)[a,r,n]
                assert (a,key,signs)not in pairs
                pairs[a,key,signs]=text
                counts[a,p,b]+=1
    for (a,k,(s,x,y)),t in pairs.items():
        u=pairs[a,k,(-s,x,y)]
        assert t!=u and t.split('"')[1::2]==u.split('"')[1::2]
        assert sorted(source.words(t))==sorted(source.words(u))
    assert set(counts.values())=={320}and len(counts)==24
    assert len(pairs)==7680 and len(set(pairs.values()))==4480
    return pin([prompts(j)for j in range(len(BLOCKS))])


if __name__=="__main__":print("SPEECHMARK",audit())
