"""R3LINKR. Held wordings and counterbalanced negative examples."""
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_cases import (World as Old,PAIRS,TURN,signature,checksum,SEE,DO,NAME,PEN)
from intent_lesson import course,HOW,WHAT,NEG

SALTS=(149113,851497)
PANELS=("open","slope","opennew","slopenew","openmore","slopemore","closed")
IDENTIFY=(
    "Which one do you think this is?", "I forgot who that is. Tell me?",
    "What is the name here again?", "Who am I showing you here?",
    "Which name is this one using?", "Who is that I have here?",
    "Can I get a name for this?", "Do you know who I mean here?",
)
REQUEST=(
    "Draw me a picture showing {}.", "Give me a drawing of {} please.",
    "Please paint {} one more time.", "I'd like you to draw {} now.",
    "Please make a sketch showing {}.", "Try drawing {} here.",
    "Will you sketch {} again for us?", "I want to see a picture of {}.",
)
FORBIDDEN=(
    "Please do not sketch {}.", "I don't want you to draw {}.",
    "I will draw {} myself.", "No drawing of {} this time.",
    "Don't paint {} for me.", "Never show a picture of {}.",
    "We should talk about {}.", "I was going to draw {} myself.",
)
assert not set(IDENTIFY)&set(SEE+WHAT)
assert not set(REQUEST+FORBIDDEN)&set(DO+HOW+NEG)


class World(Old):
    def __init__(self,salt,condition):
        extra=condition.endswith("more")
        super().__init__(salt,condition.replace("more","new"))
        self.style=condition
        if extra:
            for i,row in enumerate(self.rows):
                for j,index in ((2,i),(8,i+2)):
                    row[j]=(IDENTIFY[index%8],row[j][1])
                for j,index in ((3,i),(5,i+1),(6,i+2),(7,i+3)):
                    token=row[{3:0,5:0,6:4,7:1}[j]][1].split()[-1].rstrip(".")
                    row[j]=(REQUEST[index%8].format(token),row[j][1])
            self.proof=signature([self.rows,checksum(self.cursor,self.first,self.neighbour,
                                                    *self.films.values())])

    def negatives(self,turn=0):
        return [FORBIDDEN[(i+turn)%8].format(row[0][1].split()[-1].rstrip("."))
                for i,row in enumerate(self.rows)]


def check():
    from memory_session import standard
    for s in (1,2,3):
        seen={v[0].lower() for v in course(s)}
        for q,*_ in course(s):
            assert q not in SEE+IDENTIFY
            for word in q.lower().replace(".","").replace(",","").replace("?","").split():
                assert q.lower() not in {t.format(word).lower() for t in REQUEST+FORBIDDEN+DO}
        print(s,len(seen))
    for key in SALTS:
        for panel in PANELS:
            w=World(key,panel)
            for row in w.rows:
                assert all(q==standard(q) for q,a in row)
            assert all(s==standard(s) for s in w.negatives())
    print("paraphrase decks prepared")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
