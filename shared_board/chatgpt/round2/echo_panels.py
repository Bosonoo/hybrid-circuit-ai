"""R1R. Further phrasings written only after locking echo_book."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reply_book import Words,FAMILIAR,check_words,FILL
from reply_panels import (scenarios,N,KIND,ALTERNATE,inventory,exact_id,forbidden,held,COLOURS,
                          WORK,load_json,Q,words)
from echo_book import lesson

SALT2 = 461817
NEW = Words(
    ("You get to pick a colour first.","Would you choose a colour this time?",
     "Decide which colour you want.","Which one is your choice of colour?",
     "Please make a colour choice of your own.","Start by picking your own colour."),
    ("The colour for me will be {v}.","I think my pick will be {v}.",
     "I am going to choose {v}.","My first choice is {v}.",
     "Let me have {v} as my colour.","I am picking {v} for myself."),
    ("I have a dog and its name is {v}.","One more fact. My dog is called {v}.",
     "As for my dog, I named it {v}.","I should mention my dog is called {v}.",
     "Remember that {v} is my dog's name.","I've got a dog by the name of {v}."),
    ("Actually I want to switch my colour to {v}.","On second thought I pick {v}.",
     "I decided to change mine to {v}.","Set my choice to {v} instead.",
     "I have a different pick now. It is {v}.","Scratch that. I choose {v}."),
    ("What was the name I gave my dog?","Now can you tell me my dog's name?",
     "What name did I say my dog has?","What is it I call my dog again?",
     "Which name do I use for my dog?","Say the name of the dog I own."),
    ("Which colour was your own pick?","Can you recall what you picked?",
     "What did you end up choosing?","Let me hear your choice of colour.",
     "I forget what you chose. Can you tell me?","What is the colour you picked?"),
    ("Which colour was my own pick?","Can you recall what I picked?",
     "What did I end up choosing?","Let me hear my choice of colour.",
     "I forget what I chose. Can you tell me?","What is the colour I picked?"),
    ("Put the hand on your chosen colour.","Show me the colour of your choice.",
     "Bring the hand over to your colour.","Can you point to the one you picked?",
     "Point towards your own pick.","Go to the spot for the colour you picked."))


def fresh(s,k):
    return scenarios(s,k,SALT2,NEW)


def check():
    from project import Spoken
    from position_fit import Workshop
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    c = Spoken(d)
    known = forbidden(d,c)|set(p["known"])
    old = inventory(FAMILIAR)|inventory(lesson())|{exact_id(q) for q,a in FILL}
    old.update(exact_id(q) for q,_,_ in d["ordinary"])
    extra = Workshop(d,c,"cpu")
    old.update(exact_id(" ".join(c.pool[i] for i in row if i)) for row in np.unique(extra.old,axis=0))
    other = inventory(ALTERNATE)
    new = inventory(NEW)
    check_words(NEW)
    assert not old&other and not (old|other)&new,sorted((old|other)&new)
    print(len(old),len(other),len(new))
    seen = set()
    for make in (scenarios,fresh):
        for s in (1,2,3):
            for k in KIND:
                rows,view,rnd,h = make(s,k)
                assert len(rows)==N and rnd.shape==(9+24*(k=="L"),N,24)
                assert (view.xy%2==0).all() and (rnd[0]!=rnd[1]).all()
                assert len({tuple(r["user"]) for r in rows})==N
                assert all(1<=len(words(q))<=Q for r in rows for q in r["user"])
                assert all(r["latest"]!=r["before"] for r in rows)
                present = {r["dog"].lower() for r in rows}
                assert len(present)==N and all(held(q) for q in present)
                assert not (known|seen)&present,(known|seen)&present
                seen.update(present)
                print(s,k,h)
    print(len(seen),"held values")


if __name__=="__main__":
    check()
