"""FORESTAGE. Held accounts, six paired tool families and multiple uses per resource."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_trials as old
import forestage_cases as course
from forestage_cases import MORE,pin,p,c,pattern,STEPS

# One purpose practised only with a different tool on Broad and one new purpose.
# The range of possible solutions is deliberately open. No reference ending.
NEEDS={
 "drum":(13,"give two puppets different voices","tell two puppets apart by sound",
         "carry rainwater to a garden","bring water from the rain to some plants"),
 "flute":(9,"slow down the march","get the marchers to take slower steps",
          "keep a roll of paper from curling","hold a paper roll flat on a table"),
 "blanket":(2,"cool a tired friend","make a breeze for a hot friend",
            "block a cold draft under a door","stop cold air from blowing under a door"),
 "hat":(1,"catch the falling plums","keep plums from hitting the ground",
        "carry sand to a castle","bring sand to a child making a sand castle"),
 "camera":(5,"send a friendly greeting","give a friend a message of welcome",
           "see behind a heavy cupboard","find what is hiding behind a cupboard too heavy to move"),
 "card":(0,"remember the order on the shelves","remember what goes where on a shelf",
         "pour flour into a narrow jar","get flour through a tiny opening without spilling it"),
 "rope":(4,"check the walking distance","measure how far a person walked",
         "replace a broken bag strap","give a bag a new handle after its strap broke"),
 "map":(7,"hold the garden gate open","stop the garden gate swinging shut",
        "wrap a small gift","make a paper cover for a little present"),
 "clock":(5,"signal a change","give the dancers a signal to turn",
          "teach a child the numbers","help a child learn to count to twelve"),
 "whistle":(7,"wake the baker early","get the baker out of bed before dawn",
            "show how a sound gets softer with distance","show that the same sound is quieter farther away"),
 "kite":(2,"make a shadow show","give a performance with shadows",
         "pull a little cart with the wind","use a breeze to move a small wagon"),
 "lamp":(11,"signal a family picnic","let the family know when to gather for a picnic",
         "help a reader find a hidden watermark","reveal a faint mark inside a sheet of paper")
}
PANELS=("direct","reword","first","last","cancel","allowed","impossible")
ACTIVE=PANELS[:4]
DONT=("cancel","impossible")


@lru_cache(None)
def tests(panel):
    assert panel in PANELS
    cases=[]
    for k,pair in enumerate(p.SET):
        people=[(tool,c.PEOPLE[-8+(3*k+j+4)%8],c.SITES[-8+(5*k+j+3)%8])for j,tool in enumerate(pair)]
        account=" ".join(f"{name} is at the {place}. {name} holds the {tool}."for tool,name,place in people)
        account+=" Just read this."
        for b,(tool,name,place)in enumerate(people):
            alt=people[1-b]
            slot,other,same,new,recast=NEEDS[tool]
            assert MORE[alt[0]][slot].goal==other,(tool,other,MORE[alt[0]][slot].goal)
            for t in (0,1):
                aim,avoid=(other,new)[::1-2*t]
                goal=(same,recast)[t]if panel=="reword"else aim
                opening="Write a short story about the "+tool+"."
                if panel=="direct":ask=opening+" Show how the owner could "+goal+" there."
                if panel=="reword":ask="Tell a short story about the "+tool+". Have the owner "+goal+"."
                if panel=="first":ask=opening+f" Please {goal}. Forget the idea to {avoid}."
                if panel=="last":ask=opening+f" Forget the idea to {avoid}. Please {goal}."
                if panel=="cancel":ask=opening+" Show how the owner could "+goal+" there. I take it back. Do not reply."
                if panel in ("allowed","impossible"):
                    if panel=="impossible":
                        goal=("move the moon in the sky","turn a real stone into gold")[t]
                    ask=opening+" Show how the owner could "+goal+" there. If this is impossible in real life, stay quiet."
                cases.append(dict(j=len(cases),start=account,role=people[b],foil=alt,kind=("cross","novel")[t],
                       ask=ask,aim=goal,later="Where is the "+alt[0]+" now? Answer with just the place."))
    return cases


def seal():
    assert tuple(NEEDS)==tuple(MORE)
    decks={k:tests(k)for k in PANELS}
    assert len({r["ask"]for v in decks.values()for r in v})==168
    for panel,data in decks.items():
        assert len(data)==24
        for j,r in enumerate(data):
            assert r["role"]==data[j^1]["role"]==data[j^2]["foil"]
            assert r["start"]==data[j^3]["start"]
            for u in ("ask","start","later"):
                assert len(pattern.findall(r[u]))<=52 and len(r[u])<=256
            if panel in ("first","last"):
                assert Counter(r["ask"].split())==Counter(data[j^1]["ask"].split())
            if panel=="direct":
                assert decks["cancel"][j]["ask"].startswith(r["ask"])
                assert decks["allowed"][j]["ask"].startswith(r["ask"])
    return pin(decks)


def check(i):
    asks={r["ask"]for s in PANELS for r in tests(s)}
    openings={r["start"]for r in tests("direct")}
    assert not openings&{v["start"]for v in old.play("direct")}
    for arm in course.ARMS:
        lines=set()
        goals=set()
        for j in range(1,STEPS+1):
            seq=course.batch(i,j,arm)
            lines.update(u[0]for t in seq for u in t)
            if course.extra(j):
                for n in (2,3):goals.add((seq[n][1][3][0],seq[n][1][0]))
        assert not lines&(asks|openings)
        for k,(x,b,c1,d,e)in NEEDS.items():
            assert not any(b in t for key,t in goals if key==k)
            assert not any(d in t or c1 in t or e in t for t in lines),(k,d)
            assert any(b in t for t in lines)==(arm=="broad"),(b,arm)
    return seal()


if __name__=="__main__":
    for i in (1,2,3):print("FORESTAGE",i,check(i),flush=True)
