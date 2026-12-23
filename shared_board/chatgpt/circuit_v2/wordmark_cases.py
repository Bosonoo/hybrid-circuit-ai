"""WORDMARK. Identical action stems, opposite final owners."""
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoendsr_cases as earlier
from twoendsr_cases import STEPS,BASE,stamp,teaching,words,old

ARMS=("turn","short","next","tied","gru")
ADDED={"mepped_take":"mepped_give","late_take":"late_give"}
TRANSFER={**earlier.TRANSFER,**ADDED}
ALL=earlier.ALL+tuple(x for pair in ADDED.items()for x in pair)


def clause(s,late):
    pattern=r"\b(?:collected|delivered) the ([a-z]+) (to|from) the "
    insert=r"mepped the \1 "+("directly "if late else "")+r"\2 the "
    v,n=re.subn(pattern,insert,s)
    assert n==2 and words(v).count("mepped")==2
    return v


def held(panel):
    assert panel in ALL
    if panel in earlier.ALL:
        yield from earlier.held(panel)
        return
    for rows in earlier.held("unknown_"+panel.split("_")[-1]):
        yield [(clause(s,panel.startswith("late_")),a)for s,a in rows]


def check_pair(x,y):
    if "mepped"not in words(x[0][0]):return earlier.check_pair(x,y)
    assert len(x)==len(y)==16
    for j,(s,a)in enumerate(x):
        q,b=y[j^8]
        assert a[0]!=b[0]and a[1:]==b[1:]
        delta=[(u,w)for u,w in zip(words(s),words(q),strict=True)if u!=w]
        assert delta==[("from","to")]*2
