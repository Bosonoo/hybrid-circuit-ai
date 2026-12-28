"""WIDESPAN. Keep the same problem. Vary only how a tool and its consequence are described."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordfront_cases import FIRST,prompt as wording
from foundry_cases import deck,OBJECTS,EVENTS,LINES,TOUCH,HELD,form,pin
from loom_cell import Surface,WINDOW
from switchplate_cases import ANCHORS

BRIEF=("I tried the ~. @.","I tried the ~ and @.","I tried the ~ and immediately @.",
       "I tried the ~. At that instant @.","I tried the ~. A moment after that @.",
       "I tried the ~. Just a moment after that @.")
CORE=("old","example","header","body","reword")
SEPARATION=tuple("gap"+str(j) for j in range(2,8))
PAIRS=(("front","back"),("first","second"))
# Identical words in each pair, changing which side of the tool carries the adverb.
PAIRED=("I suddenly tried the ~ and @.","I tried the ~ and suddenly @.",
        "I quietly touched the ~. Then @.","I touched the ~. Then quietly @.")
PANELS=(*CORE,*SEPARATION,*(x for a in PAIRS for x in a))


@lru_cache(None)
def prompts(j):
    r=deck()[j]
    _,pair,flip,goal,order,_,roles,_,_=r
    direct=wording(j,"0000",0)
    familiar,= [q for q in LINES if direct.startswith(q+" ")]
    shifted=wording(j,"1000",0)
    assert shifted.startswith(HELD[0]+" ")
    sample,=[form(pair,flip,order,(familiar,u))for u in TOUCH
            if direct.startswith(form(pair,flip,order,(familiar,u))+" ")]
    suffix=direct[len(sample):]
    assert shifted.endswith(suffix)
    result=dict(old=direct,example=shifted,header=HELD[0]+direct[len(familiar):],
            body=familiar+shifted[len(HELD[0]):],reword=wording(j,"1111",0))
    def build(spec):
        pieces=[familiar]
        for k in (order,1-order):
            value=EVENTS[pair[k^flip]].result
            if ". @"in spec:value=value.capitalize()
            pieces.append(spec.replace("~",OBJECTS[pair[k]]).replace("@",value))
        return " ".join(pieces)+suffix
    result.update({p:build(q)for p,q in zip(PANELS[len(CORE):],(*BRIEF,*PAIRED),strict=True)})
    # The gap3 wording is one of the original familiar variants.
    return result


def words(s):return tuple(v.lower()for v,a in Surface.parse(s))


@lru_cache(None)
def labels(j,k):
    r=deck()[j]
    text=prompts(j)[k]
    v=words(text)
    tools=[n for n,w in enumerate(v)if w in OBJECTS][:2]
    marks=[n for n,w in enumerate(v)if w in ANCHORS][:2]
    assert len(tools)==len(marks)==2 and tools[0]<marks[0]<tools[1]<marks[1]
    wanted=r[6][0][0]
    chosen,=[n for n,q in enumerate(tools)if v[q]==wanted]
    effect=r[1][r[3]]
    assert v[marks[chosen]]==ANCHORS[effect]
    focus=[q for q in range(marks[-1]+1,len(v))if v[q]==ANCHORS[effect]]
    assert len(focus)<=1 and (focus or k=="reword")
    return v,tools,marks,chosen,(focus[0]if focus else -1)


def audit():
    assert WINDOW==6 and len(PANELS)==15
    counter=Counter()
    for j in range(FIRST,96):
        for k in PANELS:
            v,tools,marks,ix,focus=labels(j,k)
            gap=marks[0]-tools[0]
            assert gap==marks[1]-tools[1]and gap==dict(old=3,example=4,header=3,body=4,reword=4,
                  front=3,back=4,first=3,second=4,**dict(zip(SEPARATION,range(2,8))))[k]
            counter[len(v)]+=1
            assert prompts(j)[k]!=prompts(j^1)[k]and prompts(j)[k]!=prompts(j^2)[k]
        for a,b in PAIRS:assert Counter(words(prompts(j)[a]))==Counter(words(prompts(j)[b]))
    return pin([prompts(j)for j in range(FIRST,96)]),min(counter),max(counter)


if __name__=="__main__":print(audit())
