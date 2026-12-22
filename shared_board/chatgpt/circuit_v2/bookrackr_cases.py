"""BOOKRACKR. Old material intact with a separate wording challenge. Identical practice."""
import random
import re
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrack_cases as old
from bookrack_cases import (SEED,VOCAB,RIDGE,DECAY,FITS,DRAFT,NOTE,WAIT,ROLES,NATURAL,LABELS,
         PANELS,ask,practice,content,natural,source,signature)

PROJECTION=8311009
HORIZON=3
HELD=(
 "Forget the {r} {y} gave. Which {r} did {x} say?",
 "Which {r} did {x} put, rather than the one {y} wrote?",
 "Leave aside what {y} suggested. Tell me the {r} {x} picked.",
 "Which {r} did {x} give? Ignore what {y} suggested.",
 "Read {w} instead of {o}. Which {r} is there?",
 "Leave {o} alone this time. What was the {r} in {w}?",
 "I want the {r} in {w}, not the one from {o}.",
 "Set {o} aside and give just the {r} from {w}.")
SIMPLE=("Which {r} did {x} put in the account?",
        "Give the {r} from {w}. Only that word.",
        "I need the {r} that {x} brought up.",
        "Which {r} belongs to {w}?")
IDLE=("Wait for my reply.","Pause for a moment.","Don't look at any page.",
 "We are stopping for now.","No need to check that.","Do not open your story.",
 "Wait and keep everything still.","Pause and do nothing.","Never mind that request.",
 "Do not open my request.","Stop there for a moment.","Do not open the pages.",
 "Leave my request alone.","Keep that file closed.","I do not want you to look anything up.",
 "Wait until the next message.","Stop now please.","Can you leave everything closed?",
 "Keep both files shut.","Please do not check the draft.","Do not check the story.",
 "Don't open either of them.","No need for a reply.","Stop and leave the file alone.")


def outside():
    return [(a,j,r,ask(f,r,DRAFT,j),ask(f,r,NOTE,j))
        for a,pool in (("matched",HELD),("plain",SIMPLE)) for j,f in enumerate(pool) for r in ROLES]


def lock():
    def pool(arms):
        return [q for _,_,_,m,n in arms for q in (m,n)]
    new=pool(outside())+list(IDLE)
    known=pool(old.outside())+list(old.IDLE)+[q for q,_ in practice()]
    assert not set(new)&set(known) and len(new)==len(set(new))==96
    for kind,_,_,m,n in outside():
        if kind=="matched":
            assert Counter(re.findall("[A-Za-z]+",m))==Counter(re.findall("[A-Za-z]+",n))
    return signature([old.lock(),PROJECTION,HORIZON,new])
