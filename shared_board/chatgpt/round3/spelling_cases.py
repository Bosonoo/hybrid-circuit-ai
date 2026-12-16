"""R3Z. Paired unknown spellings with paired histories and held question forms."""
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_train import reserved,novel,ROLES
from topic_revision import SHORT,FOCUS,TRAIN,FOLLOW
from topic_revision_test import ASK,ASK2,NEW,OLD,MORE_ASK,prior
from topic_cases import OTHER
from word_eval import settings
from long_visit import make_panel

SEEDS=(547531,969503)
OTHER_SEEDS=(786443,479221,218473)
GAPS=("ordinary","long","lower")
ASK_FRESH=(
    "Please remind me what I named my {}.", "What do I call my {} again?",
    "Tell me the name that I gave my {}.", "What name did I use for my {}?",
    "Would you tell me my {}'s name?", "Which name have I given my {}?",
    "What name does my {} go by?", "Could I hear my {}'s name again?",
)
AGAIN=(
    "What did I name them again?", "Can you say their name again?",
    "Say the very same name again.", "What's that name again?", "Tell me their name again.",
    "What name had I given them?", "The name one more time, please.", "Can I hear that name?",
)
assert not set(ASK_FRESH)&set(TRAIN+SHORT+NEW+OLD+ASK+ASK2+prior.ASK2)
assert not set(AGAIN)&set(FOCUS+FOLLOW+MORE_ASK+prior.MORE_ASK)


def stories(salt,condition,n=64):
    assert condition in GAPS
    # Matched case and length. Within each twin pair only the originally
    # stated first name differs. A later correction makes them converge.
    words=random.Random(851579+salt)
    layout=random.Random(450079+salt)
    avoid=reserved()
    lo,hi=(3,7) if condition=="ordinary" else (8,12)
    def printed(value):
        return value.lower() if condition=="lower" else value
    def answer(role,name,new=False):
        return ("Okay, your " if new else "Your ")+role+"'s name is "+name+"."
    out=[[],[]]
    for i in range(n):
        a,b,c=layout.sample(ROLES,3)
        length=lo+i%(hi+1-lo)
        x,z=[novel(words,avoid,length) for _ in range(2)]
        y,v=[novel(words,avoid,words.randint(lo,hi)) for _ in range(2)]
        social=layout.choice(OTHER)
        q=ASK_FRESH[i%len(ASK_FRESH)].format(a)
        p=AGAIN[(i//len(ASK_FRESH))%len(AGAIN)]
        for j,first in enumerate((x,z)):
            out[j].append([
                (f"My {a}'s name is {printed(first)}.",answer(a,first,True),"intro",0),
                (f"My {b} is called {printed(y)}.",answer(b,y,True),"second",0),
                (*social,"social",0),
                (q,answer(a,first),"first",3),
                (p,answer(a,first),"follow",4),
                (f"Actually, my {a}'s name is {printed(v)}.",answer(a,v,True),"edit",0),
                (f"What is my {b}'s name?",answer(b,y),"neighbour",5),
                (f"What is my {a} called?",answer(a,v),"revised",2),
                (f"What is my {c}'s name?","I don't know.","missing",0)])
        assert out[0][-1][0][0]!=out[1][-1][0][0]
        assert [t[0] for t in out[0][-1][1:]]==[t[0] for t in out[1][-1][1:]]
        assert out[0][-1][3][1]!=out[1][-1][3][1]
    return out[0]+out[1]


def retained(salts=OTHER_SEEDS):
    (long,mixed,paired),_=settings(salts)
    r=random.Random(salts[0]+53717)
    avoid=reserved()
    names=[novel(r,avoid,r.randint(8,12)) for _ in range(448)]
    more=make_panel(salts[0]+4937,people=names)
    return dict(five=long,mixed=mixed,two=paired,more=more)


if __name__=="__main__":
    for k in SEEDS:
        for v in GAPS:
            panel=stories(k,v)
            assert len(panel)==128 and all(len(t)==9 for t in panel)
    print("case and practice separation checked",len(reserved()))
