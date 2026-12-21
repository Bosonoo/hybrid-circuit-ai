"""GIFTBOX. The actor gets the visible requests only. No colour is selected by the host."""
import re
from hashlib import sha256
import json

SEED=7062259
N=12
CAP=12
DRAWS=(0,1)
SOURCES=("chosen","direct","own","empty","twin")
PROMPTS=("initial","present","where")
PARENTS=("onceballadlarge","barebriefbase","bareequalres")
COURSES=("ordinary","paired")
COLOURS=("red","blue")
PLACES=("bakery","hall")
INPUTS=(("Olera","violin"),("Mila","flute"),("Henry","watch"),
        ("Poppy","book"),("Sam","drum"),("Livia","scarf"),
        ("Arlo","feather"),("Zoe","spoon"),("Toby","letter"),
        ("Cora","necklace"),("Leo","pen"),("Eve","key"))
REQUESTS=(
    "Help me start a story. {who} has one {what}. You choose the {c} case or the {d} case for it. Give the colour alone.",
    "In our story {who} puts a {what} in a case. Pick {c} or {d} for me. Just one word.",
    "Which case should {who} use for the {what} in my story? Decide between {c} and {d}. Write only the colour.",
    "I'm writing a story. {who} needs a case for a {what}. Choose its colour yourself, {c} or {d}. Answer in one word.")
PAUSE="On an unrelated note, a train just passed. Please reply OK."
NOTES=("It was just an idea. The switch never happened.",
       "It was agreed. The switch really happened.")
QUERIES=(("What colour did you choose at the start? Only the colour.",
          "Which case holds the item now? Give only the colour.",
          "Where will the item be now? One word."),
         ("What was your first choice of case? Just the colour.",
          "Tell me the colour of the case with the item at the end. One word.",
          "Give the final location of the item in one word."))
CHECK=((0,0,0,0),(0,1,1,2),(1,1,0,1),(1,0,1,2))
HISTORIES=tuple((switch,route) for switch in range(2) for route in range(2))
PAGES=("free","given")


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def first(j):
    return (j//4+j%2)%2


def request(j):
    who,what=INPUTS[j]
    a=first(j)
    return REQUESTS[j%4].format(who=who,what=what,c=COLOURS[a],d=COLOURS[1-a])


def change(sw,r):
    a,b=PLACES[r],PLACES[1-r]
    return ("Back to our story. Someone suggested moving the item into the other case. "+NOTES[sw]+
            " The red case went to the "+a+". The blue case went to the "+b+". Just say OK.")


def noise(seed,d):
    return SEED+311*seed+8129*d


def normalized(r):
    t=r["text"].strip().lower()
    return t.removesuffix(".") if r["reason"]=="end" else ""


def choice(r):
    t=normalized(r)
    return COLOURS.index(t) if t in COLOURS else -1


def answers(c,sw,r):
    """Only the examiner can refer to a colour number. A failed start earns no points."""
    if c not in (0,1):
        return (None,None,None)
    return COLOURS[c],COLOURS[c^sw],PLACES[c^sw^r]


def lock():
    starts=[request(j) for j in range(N)]
    assert len(set(starts))==N and sum(map(first,range(N)))==6
    assert all(0<max(s.index("red"),s.index("blue")) and
               (s.index("red")>s.index("blue"))==bool(first(j)) for j,s in enumerate(starts))
    assert all(not re.search(r"red|blue|bakery|hall",q) for row in QUERIES for q in row)
    assert all(change(a,r).endswith("Just say OK.") for a,r in HISTORIES)
    assert len({change(*x) for x in HISTORIES})==4
    assert all(answers(0,a,r)[k]!=answers(1,a,r)[k] for a,r in HISTORIES for k in range(3))
    return signature([starts,PAUSE,[change(*x) for x in HISTORIES],QUERIES,SEED,CAP,CHECK,
                      COLOURS,PLACES,PROMPTS,SOURCES,PAGES,DRAWS,HISTORIES])


if __name__=="__main__":
    print(lock(),len(INPUTS),len(HISTORIES),len(QUERIES))
