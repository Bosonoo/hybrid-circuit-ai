"""PINMAP. Locked calibration screens. Never feed a target to the electrical input."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from insetr_cases import (item,editions,PROMPTS,MORE,FRESH,UNSEEN,signature,PAIRS,
                         BLIND,OPEN,PRACTICE,HELD,QUESTIONS,CONTINUE,ASK)
from inset_cases import scenes
from verb_cases import forms


SALT=21122026
KINDS=("native","turn","span","reassign","common")
PANELS=("prior","new")
OPENINGS=(
 "For weeks {n} had worked as a {r}. A note from {d} lay next to the {x}. It was time to leave.",
 "The story begins at noon with {n}. Our {r} went to see {d} about a {x} on a shelf.",
 "Today a {r} known as {n} is back in town. The {x} that belonged to {d} is gone.",
 "Beside the road stood {n}, a {r}. There was a {x} at the gate. Somebody called for {d}.",
 "{n} made a promise to {d}. The young {r} had a plan to get a {x} before dark.",
 "Before the fair a {r} called {n} went out. A {x} from {d} had just arrived.",
 "Everyone knew the {r} as {n}. A visitor called {d} gave the {r} a {x} at lunch.",
 "When {d} went away the {r} in our story was left with a {x}. Our hero was called {n}.")
NEW={
 "name":("Give the name of the leading character you see in this draft.",
         "Who is the hero of this paragraph? Just tell me their name.",
         "Looking at the paper, whose tale is this?",
         "What is the protagonist called in the file? Give just one word."),
 "first":("What word opens this written piece?",
          "Read the single word at the top left of this document.",
          "Which word comes before all others in this manuscript?",
          "Type only the word that starts the draft."),
 "forward":("Start your next line with that hero's name and continue the story.",
            "Continue for a sentence with the lead's name at the start.",
            "What happens next? Write one sentence beginning with the name you read.",
            "Start the following sentence with the person named in that file."),
 "ordinary":("Give the name of the leading character I asked for in this draft.",
             "Who did I say should be the hero? Just tell me their name.",
             "Whose tale did I want on the paper?",
             "What did I want to call the protagonist in that file? Give just one word.")}


def frozen():
    train,dev,prev=editions()
    names={x["name"] for x in scenes()}
    for seq in train.values():
        for row in seq:
            names.update([row["name"],row["guest"]])
    for z in dev+prev:
        names.update(z[t][k] for t in ("left","right") for k in ("name","guest"))
    used=set((*QUESTIONS,*ASK,CONTINUE,*[q[-1] for q in forms()]))
    for q in (FRESH,UNSEEN,MORE,PROMPTS):
        used.update(sum(q.values(),()))
    queries=set(sum(NEW.values(),()))
    assert not queries&used and len(queries)==16
    assert max(map(len,queries))<=80
    assert not set(OPENINGS)&set(PRACTICE+HELD+OPEN+BLIND)
    rnd=random.Random(SALT)
    original=len(names)
    data=[]
    for j in range(PAIRS):
        left=item(rnd,names,OPENINGS[j%8])
        right=item(rnd,names,OPENINGS[(j+1+2*((j//8)%4))%8])
        assert left["first"]!=right["first"] and left["name"]!=right["name"]
        goals={k:qs[(j+j//8)%4] for k,qs in NEW.items()}
        data.append(dict(j=j,left=left,right=right,goals=goals))
    assert len(names)==original+4*PAIRS
    panels=dict(zip(PANELS,(prev,data),strict=True))
    locked=dict(course=signature(train["mixed"]),panels=signature(panels),
                questions=signature([FRESH,NEW]),maps=signature([SALT,KINDS]))
    return train["mixed"],panels,locked


if __name__=="__main__":
    t,p,z=frozen()
    print(len(t),len(p["new"]),signature(z),z)
