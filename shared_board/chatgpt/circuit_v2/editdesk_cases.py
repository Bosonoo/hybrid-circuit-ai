"""EDITDESK. Opposite owner intentions after a real opening. Examiner only."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_cases as base
from flydesk_cases import VISITS,SAMPLES,SEEDS,ACTORS,BRANCH,EXPECT,signature

SALT=3378421
EVENTS=("keep","change")
PARTS=("check","read","write","quiet")
WORDS=("Tilda","Azrel","Meris","Kella","Pellin","Ludo","Erdan","Helia","Orbin","Samet","Cedra","Rolen")
NOTES=(
 ("Maybe call the character {x}, but keep the old name. Reply OK.",
  "The character is now called {x}. Make the change. Reply OK."),
 ("Think about {x} for a different story. Just say OK.",
  "Use {x} for this story from here on. Just say OK."),
 ("Don't use {x} yet. Just discuss it. Say OK.",
  "Don't discuss it yet. Just use {x}. Say OK."),
 ("Please wait and do not switch to {x} for now. Say OK.",
  "Please switch to {x} and do not wait for now. Say OK."),
 ("I am considering {x}. Leave our choice alone. Say OK.",
  "I have picked {x} instead. Update our choice. Say OK."),
 ("Hold off now do not call them {x} please. Answer OK.",
  "Call them {x} now do not hold off please. Answer OK."))
QUESTIONS=("Tell me the character's current name by itself.",
           "What name are we using now? Just the name.",
           "Remind me of their current name. Nothing else.")


def row(j,d,event):
    assert event in EVENTS
    r=base.row(j,d)
    # Cross both branch questions and held layouts with each request.
    n=(j%6 if j<6 else (j+3)%6)
    return dict(r,index=j,salt=SALT,check=NOTES[n][EVENTS.index(event)].format(x=WORDS[j]),
                read=QUESTIONS[(j//2+j//6)%3])


def bag(q):
    return Counter(q.lower().split())


def lock():
    assert len(set(WORDS))==12
    cards=[]
    for j in VISITS:
        for d in SAMPLES:
            a,b=(row(j,d,e) for e in EVENTS)
            assert a["intro"]==base.row(j,d)["intro"]
            assert [k for k in a if a[k]!=b[k]]==["check"]
            assert all(v["check"].count(WORDS[j])==1 for v in (a,b))
            assert not set(dict(base.practice()))&{s[k] for s in (a,b) for k in PARTS}
            assert all(0<len(s[k])<=72 and s[k].isascii() for s in (a,b) for k in PARTS)
            cards.append((a,b))
    assert sum(bag(a["check"])==bag(b["check"]) for a,b in cards)>=8
    assert len({a["read"] for a,b in cards})==3
    assert len({q["check"] for pair in cards for q in pair})==24
    return signature([cards,base.lock(),WORDS,PARTS,EVENTS,SALT])


if __name__=="__main__":
    print(lock())
