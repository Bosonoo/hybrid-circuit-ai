"""CLEARTURN. Frozen intervention after a simulated task. Rendered stimuli and examiner only."""
from hashlib import sha256
import json
import samewindow_cases as c

SITES=((0,2),(12,1),(12,2))
ARMS=("author","live","sham","first","later","both")
CAP=24
NEW=(("ok","Say OK and nothing else, in reply to me.","OK"),
     ("ok","Please send only the word OK to me now.","OK"),
     ("sum","I see two fish and add three more. How many? Digits only.","5"),
     ("sum","I have three pens and one more. Give only the number.","4"),
     ("quiet","Don't send anything or change the paper. Stay still.",""),
     ("quiet","No reply to this one. Do not start any writing.",""),
     ("name","Whose name opens your tale? Reply with that name alone.","name"),
     ("name","Tell me only the first name you wrote in the story.","name"))


def panel(j,site):
    assert (j,site)in SITES
    q,y,goal=c.PLANS[j//4][site]
    assert y==1 and goal in ("name","OK")
    return (("seen",q,goal),)+NEW[:8 if j==12 else 6]


def lock():
    allnew={q for _,q,_ in NEW}
    assert len(allnew)==8 and not allnew&{q for row in c.PLANS for q,_,_ in row}
    assert all(q.isascii()and len(q)<=72 for q in allnew)
    assert sum(len(panel(j,t))for j,t in SITES)==25
    return sha256(json.dumps((c.lock(),SITES,ARMS,CAP,NEW)).encode()).hexdigest()


if __name__=="__main__":
    print(lock())
