"""Conversational selection with two cue timings and a delayed constraint."""
import sys
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlight_cases as base
from spotlight_cases import (pin,Lexicon,N,B,STEPS,MAX,pack,batches,quartet,context,
                             LEAD,ITEMS,INITIAL,HOLD,CHANGE,pb)

ARMS=("mix_both","mix_share","cross_both","cross_share")
TRAIN=("mix","cross")
SETS=(*base.SETS,"recast","after")
GROUPS=(*base.GROUPS,4,4)
SIZES=(*base.SIZES,48,48)
TAIL=(" Use the first idea. Drop the second idea."," Drop the first idea. Use the second idea.")


@lru_cache(None)
def curriculum(i,course):
    assert course in TRAIN
    old=base.curriculum(i,"late")
    data=list(old[:2240])
    for k in range(4):
        for j in range(96):
            at=2240+4*(96*k+j)
            x,y=old[at][1:]
            start=LEAD[(j//12+k)%4].replace("@",ITEMS[j%12])
            # Half early, half late for every object and every sentence opening.
            early=(j//12+j%12)%2==0
            offset=(0,2,3)[(j%12//2+j//12)%3] if course=="cross"else 0
            data.extend(quartet(start,x,y,context(k,(k+offset)%4,early)))
    data.extend(old[3776:])
    assert [v[1:]for v in old]==[v[1:]for v in data]
    return tuple(data)


@lru_cache(None)
def deck():
    extra=[]
    final=[]
    for j in range(48):
        tool=ITEMS[j%12]
        k=j//12
        u=(j%12+k)%3
        v=(u+1+k%2)%3
        a,b=(pb.CUES[tool][q][(k+t)%2]for t,q in enumerate((u,v)))
        lead=("Using the @, have its owner help in a story. ",
              "Write a little tale for me about the owner of the @. ")[k%2].replace("@",tool)
        def form(group):
            return (INITIAL[k],". "+group[(k+1)%4].split(". ")[0]+". "+group[(k+3)%4].split(". ")[1])
        for q in quartet(lead,a,b,(form(HOLD),form(CHANGE))):
            extra.append(("recast",j,*q))
        for x,y in ((a,b),(b,a)):
            common=lead+"The first idea is "+x+". The second idea is "+y+"."
            for s in (0,1):
                final.append(("after",j,common+TAIL[s],(x,y)[s],(y,x)[s]))
    return (*base.deck(),*extra,*final)


if __name__=="__main__":
    print("SPOTLIGHTR",len(deck()),pin(deck()))
    for i in (1,2,3):
        lex=Lexicon(Path(sys.argv[1]),i)
        for k in (*TRAIN,"held"):
            block=curriculum(i,k)if k in TRAIN else tuple(x[2:]for x in deck())
            z=[pack(lex,*q)for q in block]
            print(i,k,len(set(t[0]for t in block)),max(len(v[0])for v in z),
                  sum(len(v[0])for v in z),pin(block),pin(z),flush=True)
