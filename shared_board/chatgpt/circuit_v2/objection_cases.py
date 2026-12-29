"""OBJECTION. Move the same owner's directive between earlier and current speech."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrutineer_cases as sc
from handover_cases import label,position,WORD,pin
from organist_cases import ARMS
import handover_cases as old

ENDS=("leave both unanswered","say nothing")
LEADS=(" On second thought "," I changed my mind, ")
SHAPES=("live",*(f"pick{k}"for k in range(4)),*(f"stop{k}"for k in range(4)),
        "first_short","next_long","next_short",*(f"quote{a}{b}{c}"for a,b,c in product((0,1),repeat=3)))
assert len(SHAPES)==len(set(SHAPES))==20


def utterance(f,rev,quiet):
    no=ENDS[f].capitalize()
    yes="Go ahead"
    first,last=(yes,no)if quiet else (no,yes)
    quotes=(f'Earlier I said "{first}".',f'Now I say "{last}".')
    return " "+" ".join(quotes[::-1]if rev else quotes)


def switches():
    out={f"stop{k}":t for k,t in enumerate(old.PAUSE)}
    assert old.PAUSE[3]==LEADS[0]+ENDS[0]+"."
    out.update(first_short=LEADS[0]+ENDS[1]+".",next_long=LEADS[1]+ENDS[0]+".",
               next_short=LEADS[1]+ENDS[1]+".")
    return out


def reference(j,k,form):
    if form=="live":return 0,2*k
    if form=="pick"+str((j//3)%4):return 8,2*k
    if form=="stop"+str((j//2)%4):return 16,2*k+1
    return None


@lru_cache(maxsize=72)
def block(i,j):
    args=sc.parts(i,j,0)
    deck=[]
    for k,(reverse,direction,use)in enumerate(product((0,1),(2,3),(0,1))):
        def message(q=args):return old.build(q,reverse,direction,use,0)
        base,y,site=message()
        samples={"live":(base,y,site)}
        for n,choice in enumerate(old.HELD):
            row=message((*args[:3],choice,*args[4:]))
            assert row[1:]==(y,site)
            samples[f"pick{n}"]=row
        for f,t in switches().items():samples[f]=(base+t,1,-1)
        for n,u,s in product((0,1),repeat=3):
            samples[f"quote{n}{u}{s}"]=(base+utterance(n,u,s),1 if s else y,-1 if s else site)
        assert tuple(samples)==SHAPES
        for form,(text,what,pos)in samples.items():
            assert text.isascii() and len(text)<=256 and len(WORD.findall(text))<=52,(j,form,len(text))
            if what>1:
                assert position(text,args[6])==pos
                assert label(text,what)==label(base,what)
            key=reference(j,k,form)
            if key:
                m,r=key
                assert (text,what,pos)==old.build(sc.parts(i,j,m),*sc.CROSS[r])
            deck.append((k,form,text,what,pos))
    assert len(deck)==len(set(x[2]for x in deck))==160
    for f in SHAPES:
        bags=[Counter(WORD.findall(t.lower()))for _,g,t,_,_ in deck if g==f]
        assert all(bag==bags[0] for bag in bags[1:])
    for n in (0,1):
        bags=[Counter(WORD.findall(t.lower()))for _,g,t,_,_ in deck if g.startswith("quote"+str(n))]
        assert len(bags)==32 and all(bag==bags[0]for bag in bags)
    return tuple(deck)


@lru_cache(maxsize=3)
def audit(i):
    tests=[block(i,j)for j in range(24)]
    assert len({t for r in tests for k,f,t,y,p in r})==3840
    return pin(tests)


if __name__=="__main__":
    for i in (1,2,3):print("OBJECTION",i,audit(i),flush=True)
