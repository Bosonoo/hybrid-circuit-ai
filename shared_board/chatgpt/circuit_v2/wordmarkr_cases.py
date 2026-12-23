"""Three positions in which late evidence can become available."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordmark_cases as c
from wordmark_cases import stamp,words

ARMS=("first","second","third","sum","compete","gru")
ADDED={"quiet":"quietly","care":"quite carefully","warning":"without any warning"}
PAIRS={**c.TRANSFER,**{k+"_take":k+"_give"for k in ADDED}}
OTHER={**PAIRS,**{v:k for k,v in PAIRS.items()}}
TEST=("mepped_take","late_take","quiet_take","care_take")
ALL=c.ALL+tuple(k+"_"+d for k in ADDED for d in ("take","give"))


def held(panel):
    if panel in c.ALL:
        yield from c.held(panel)
        return
    key,direction=panel.split("_")
    gap=ADDED[key]
    for group in c.held("mepped_"+direction):
        updated=[]
        for message,gold in group:
            v,n=re.subn(r"\b(mepped the [a-z]+) (from|to) the ",
                        lambda m:m[1]+" "+gap+" "+m[2]+" the ",message)
            # "Quietly" also occurs before the invented verb in the parent.
            # Undo only our two insertions. Keep all original adverbs.
            unmade,nback=re.subn(r"\b(mepped the [a-z]+) "+re.escape(gap)+r" (from|to) the ",
                              lambda m:m[1]+" "+m[2]+" the ",v)
            assert n==nback==2 and unmade==message
            updated.append((v,gold))
        yield updated


def decks():
    rows={p:list(held(p))for p in ALL}
    for p,other in PAIRS.items():
        for a,b in zip(rows[p],rows[other],strict=True):
            if p in c.ALL:c.check_pair(a,b)
            else:
                assert len(a)==len(b)==16
                for j,(s,u)in enumerate(a):
                    text,v=b[j^8]
                    assert v[0]!=u[0]and u[1:]==v[1:]
                    assert [(m,n)for m,n in zip(words(s),words(text),strict=True)if m!=n]==[("from","to")]*2
    return rows
