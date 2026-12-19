"""Practice conversations for the conductance study. Test inputs only veto."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from crossbar_cases import FAMILIAR,layouts,end,cases,NUM
from book_weave import ROOT,Tokenizer,make,key,restrictions,practice,signature,reserved,turns

SALT=2781460
LINK=("{0} leads to {1}.","{0} points to {1}.","Go from {0} to {1}.",
      "From {0} we get to {1}.","One move from {0} takes us to {1}.",
      "You go to {1} from {0}.","{1} comes after {0}.","After {0} comes {1}.")
PROMPT=("Go {n} {step} from {a}. What word do you get?",
        "What is {n} {step} away from {a}?",
        "I start at {a} and follow {n} {step}. Where am I?",
        "Start from {a} and go {n} {step}. What's the end word?",
        "Where do you end up by moving {n} {step} from {a}?",
        "Follow the path from {a} for {n} {step}. Which word is there?")
POST=(" Only one word."," Answer with the word alone."," No extra words.",
      " Just the word, please."," One word.","", " Give only the answer.")


@lru_cache(1)
def exclude():
    old=restrictions()
    hold={key(d[t]) for d in cases() for t in ("map","question","one","second")}
    return lambda s: old(s) or any(key(t) in hold for a,t in s if a=="user")


def problem(r):
    n=r.choice((1,2,2,3,3,3))
    depth=r.randint(1,n)
    place=r.randrange(depth)
    start=r.choice(("Here are some paths. ","Follow these directions. ","My map. ","","","",""))
    style=r.choice(LINK)
    count=r.choice((str(depth),NUM[depth]))
    form=r.choice(PROMPT)
    term=r.choice(("step","move","link","hop"))
    unit=term+("s" if depth>1 else "")
    after=r.choice(POST)
    # Vary turn boundaries and interrupting requests independently of answers.
    delay=r.randrange(10)
    receipt=r.choice((" Tell me OK for now."," Just reply OK."," Say OK if you understand.",
                      " Remember this and respond with OK."," Keep this map and just say OK."))
    a,b=r.randint(1,6),r.randint(1,6)
    word=r.choice(["bright","green","soft","kind","happy","tall","apple","yellow","warm"])
    extra=r.choice([("What is the opposite of up? One word.","down"),
                    (f"Only a number please. What is {a} + {b}?",str(a+b)),
                    (f"Repeat only this word. {word}",word),
                    ("Is a cow a plant? Answer yes or no.","no"),
                    ("I may want you to write a story later. Wait for now.","I'll wait."),
                    ("Tell me two shapes.","Circle and square.")])
    for name,edges in layouts(r,FAMILIAR,n,place):
        maps=start+" ".join(style.format(*pair) for pair in edges)
        prompt=form.format(a=name,n=count,step=unit)+after
        answer=end(name,edges,depth)
        if delay<6:
            yield "direct"+str(depth),turns(maps+" "+prompt,answer)
        elif delay<8:
            yield "next"+str(depth),turns(maps+receipt,"OK",prompt,answer)
        else:
            yield "pause"+str(depth),turns(maps+receipt,"OK",*extra,prompt,answer)


def lessons(group,counters):
    assert group=="paths"
    r=Random(SALT)
    other=iter(practice(Random(SALT+1)))
    reject=exclude()
    seen=set().union(*(reserved(genre)[0] for genre in ("chat","lessons","fiction")))
    # Three paired draws per four single draws in expectation. Whole twins
    # are filtered together and presented to the same continuous sampler.
    while True:
        branch=r.randrange(7)<3
        batch=list(problem(r)) if branch else [next(other)]
        rows=[s for k,s in batch]
        sig=[signature(s) for s in rows]
        if len(set(sig))!=len(sig) or any(v in seen for v in sig):
            counters["duplicate"]+=len(rows)
            continue
        if any(reject(s) for s in rows):
            counters["excluded"]+=len(rows)
            continue
        seen.update(sig)
        for k,s in batch:
            assert all(who==("user","assistant")[j%2] and t for j,(who,t) in enumerate(s))
            counters[k]+=1
            counters["routes" if branch else "others"]+=1
            counters["multi"]+=len(s)>2
            yield s


if __name__=="__main__":
    make("paths",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),8000000,sampler=lessons)
