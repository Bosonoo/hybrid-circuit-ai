"""SEAFARER. Pair the first twelve groups of each locked panel with the original short-answer tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from headland_cases import block,w,manifest,pin,STYLES
from archway_language import prior,LIMIT

ARMS=("register","bound")
VISITS=(("prior",0),("past",1),("past",2),("past",4),("past",6),
        ("further",4),("further",6),("distant",4),("distant",6),("remote",4),("remote",6))


def cases(k):
    a,d=VISITS[k]
    if not d:return prior()
    return tuple(row[:5]for row in block(a,d)[:48])


def seal():
    deck=[cases(k)for k in range(len(VISITS))]
    for k,v in enumerate(deck):
        assert len(v)==48
        if not k:continue
        assert all(r[1]==v[j^2][1]and r[0]==v[j^1][0]for j,r in enumerate(v))
    return pin([manifest(),VISITS,deck])


if __name__=="__main__":print(seal())
