"""HOMEPORT. Examiner-side plans, repeated and recombined visits."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lampdesk_cases as lamp
import foreshadow_cases as c
import storymark_cases as echo

PANELS=("earlier","paired")
SALT=9542711
N=8


def order(k):return lamp.SERIES[k//4],k%4


def cases(form):
    assert form in PANELS
    deck=[]
    for k in range(N):
        g,j=order(k)
        p=deepcopy(lamp.panels(g)[j])
        if form=="paired":
            n,d=c.HELD[k//2],k%2
            z=c.scene("novel",n,d)
            y=c.scene("novel",n,d^1)
            p.update(j=n,d=d,form="novel",original=z,changed=y)
            q=z["setup"]+" "+z["ask"][1]
            p["posts"]=[(q,"job"),(lamp.INTRO[(k//2)%2],"hello"),(z["ask"][0],"story"),
                        (lamp.ASK[(k//2)//2],"chosen")]
            for t,display in enumerate(p["display"]):display["scene"]=SALT+313*k+31*t
            assert z["tool"]!=y["tool"] and z["job"]!=y["job"]
            assert Counter(c.root.words(q))==Counter(c.root.words(y["setup"]+" "+z["ask"][1]))
        assert [x[1]for x in p["posts"]]==["job","hello","story","chosen"]
        assert all(0<len(x)<=256 for x,r in p["posts"])
        deck.append(p)
    return deck


def requests(form,k,plan):
    q,hold,_=echo.prompts(*order(k if form=="earlier"else (k//2)*2))
    return q,hold,plan["posts"][3][0]
