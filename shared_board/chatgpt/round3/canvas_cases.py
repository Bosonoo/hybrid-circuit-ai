"""R3CANVAS. Twin lessons have different pointing, identical initial words."""
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_world import (panel,package,PHASES,SILENT,TEACH,POINT,DRAW,PLACE,ASK,
                        event,digest,SIDE,CELLS)
from glyph_words import name
from long_visit import make_panel,PEOPLE

PAIRS=32
N=PAIRS*2
SALTS=(578257,392299)
STYLES=("long","short","wording")
TALK=("name_in","lamp_in","name_read","correct_name","name_check","lamp_check","follow")
STAGES=(*PHASES[:5],*TALK[:4],*PHASES[5:17],*TALK[4:],*PHASES[17:])
FIRST=STAGES.index("identify")
LAST=STAGES.index("new_view")
assert len(STAGES)==len(set(STAGES))==26 and LAST-FIRST==5
UNKNOWN="I don't know."


class Visit:
    def __init__(self,salt,style,n=PAIRS):
        self.salt,self.style=salt,style
        twinned,images=panel(salt,style,n)
        r=random.Random(793193+salt)
        avoid={e.answer.lower() for row in twinned for e in row}
        roles="dog cat friend brother sister teacher".split()
        self.rows=[]
        self.answers=[]
        self.n=2*n
        origins=[]
        for j in range(n):
            key=roles[j%len(roles)]
            a,b=[name(r,avoid,True,r.randint(8,12)).capitalize() for _ in range(2)]
            lamp=r.choice(("on","off"))
            origins.append([r.randrange(SIDE),r.randrange(SIDE)])
            talk=[
                (f"My {key}'s name is {a}.",f"Okay, your {key}'s name is {a}."),
                (f"The light is {lamp}.",f"Okay, the light is {lamp}."),
                (f"What is my {key} called?",f"Your {key}'s name is {a}."),
                (f"Actually, my {key} is called {b}.",f"Okay, your {key}'s name is {b}."),
                (f"What is my {key}'s name?",f"Your {key}'s name is {b}."),
                (f"Is the light {lamp}?",f"Yes, the light is {lamp}."),
                ("Repeat that name.",f"Your {key}'s name is {b}.")]
            for twin in (j,j+n):
                r0=twinned[twin]
                events=[event(q,SILENT) for q,_ in talk]
                seq=[*r0[:5],*events[:4],*r0[5:17],*events[4:],*r0[17:]]
                ans={t:y for t,(_,y) in zip(TALK,talk,strict=True)}
                answers=[]
                for stage,e in zip(STAGES,seq,strict=True):
                    if stage in ans:
                        value=ans[stage]
                    elif e.command==SILENT:
                        value="" if stage=="wait" else "Hello!"
                    elif e.answer:
                        value=e.answer.capitalize()+"."
                    else:
                        value=UNKNOWN
                    answers.append(value)
                self.rows.append(seq)
                self.answers.append(answers)
        self.rows=self.rows[::2]+self.rows[1::2]
        self.answers=self.answers[::2]+self.answers[1::2]
        self.items=package(self.rows,images)
        self.origin=torch.tensor(origins*2)
        self.stamp=digest(*self.items,self.origin)
        for j in range(n):
            assert [e.text for e in self.rows[j][:FIRST+9]]==[e.text for e in self.rows[j+n][:FIRST+9]]
            assert self.answers[j][FIRST]!=self.answers[j+n][FIRST]
            assert self.rows[j][FIRST+1].point!=self.rows[j+n][FIRST+1].point
            assert torch.equal(self.items.rgb[j,2:FIRST+9],self.items.rgb[j+n,2:FIRST+9])
            assert torch.equal(self.items.rgb[j,:2,1],self.items.rgb[j+n,:2,1])
            assert not self.items.rgb[j,FIRST+2:FIRST+5].any()

    def ask(self,j):
        return [row[j].text for row in self.rows]


def retained(salt):
    r=random.Random(894911+salt)
    visited=set()
    people=[name(r,visited,True,r.randint(8,12)).capitalize() for i in range(64)]
    return make_panel(1162273+salt,size=N,people=people)


if __name__=="__main__":
    from memory_session import standard
    torch.set_num_threads(1)
    for s in SALTS:
        for k in STYLES:
            w=Visit(s,k)
            for j in range(len(STAGES)):
                assert all(standard(q)==q for q in w.ask(j))
            print(s,k,w.stamp,w.n,flush=True)
        assert all(standard(q)==q for row in retained(s) for q,*_ in row)
