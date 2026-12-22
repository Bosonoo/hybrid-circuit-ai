"""INQUIRY. Contrast the job, name and object on opposite sides of the same history."""
from pathlib import Path
import itertools
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underline_cases as u
from book_train import signature
import spotread_cases as spot

SALT=1682197
FITS=("answer","paired","shuffle")
MODES=("fixed",*FITS)
PANELS=("new","retention","common")
SOURCES=(("my request","your story"),("my message","your page"),
         ("my note","your draft"),("my instructions","your opening"))
LEADS=(
 "From {s}, say the {w} alone.",
 "I want the {w} from {s}.",
 "What was the {w} in {s} again?",
 "Remind me about the {w} in {s}.",
 "Which {w} appeared in {s}?",
 "Read {s}. What is the {w}?",
 "The {w} in {s}. Tell me that.",
 "Look in {s} for the {w}.")
TERMS=(("person's name","name","character's name","name"),
       ("job","occupation","line of work","profession"),
       ("object","item","thing","possession"))
SPECIFIC=(
 ("Who is the person in my request?",
  "What did my character do for work?",
  "What did my person have with them?",
  "Who did you put first in your story?",
  "What did your character do for work?",
  "What thing did your person have with them?"),
 ("What did I call them in my message?",
  "What career did I give the person?",
  "Which thing did I say they had?",
  "What did you call them in your opening?",
  "What career did you write down?",
  "Which thing did you write that they had?"))
UNSEEN=(
 ("Give me the name I sent, in a word.",
  "Give me the job I sent, in a word.",
  "Give me the object I sent, in a word.",
  "Give me the name you wrote, in a word.",
  "Give me the job you wrote, in a word.",
  "Give me the object you wrote, in a word."),
 ("Your page aside, which name did my note use?",
  "Your page aside, which occupation did my note use?",
  "Your page aside, which item did my note use?",
  "My note aside, which name did your page use?",
  "My note aside, which occupation did your page use?",
  "My note aside, which item did your page use?"),
 ("Go by my words. Who was it?",
  "Go by my words. How did they earn a living?",
  "Go by my words. What were they carrying?",
  "Go by your words. Who was it?",
  "Go by your words. How did they earn a living?",
  "Go by your words. What were they carrying?"),
 ("I gave you a character. Say their name.",
  "I gave you a character. Say their profession.",
  "I gave you a character. Say their possession.",
  "You wrote a character. Say their name.",
  "You wrote a character. Say their profession.",
  "You wrote a character. Say their possession."))
DISPLAY=("There was a {j} named {n} who had a {v}.",
         "A {v} belonged to {n}, a local {j}.",
         "{n}, the new {j}, found a {v} outside.",
         "The {j} is {n}. A {v} came along too.")


def practice():
    yield from SPECIFIC
    for lead,sides,slot in itertools.product(LEADS,SOURCES,range(4)):
        yield tuple(lead.format(s=src,w=col[slot]) for src in sides for col in TERMS)


def deck(which):
    if which in ("retention","common"):
        return u.build("style" if which=="retention" else "regular")
    assert which in ("new","lesson")
    learn=which=="lesson"
    r=random.Random(SALT+int(learn))
    out=[]
    for j in range(128 if learn else 64):
        values=list(zip(*(r.sample(col,2) for col in (u.WORDS if learn else u.FRESH))))
        # Same language on both surfaces. Neither side nor topic follows from the story format.
        if learn:
            formats=u.STYLE+u.DIFFERENT
            fmt=r.choice(formats)
            asks=[r.choice(a) for a in u.ASK]
        else:
            fmt=DISPLAY[(j//4)%4]
            asks=UNSEEN[j%4]
        for k in (0,1):
            v,w=values[k],values[1-k]
            row=dict(owner=u.render(fmt,v),page=u.render(fmt,w),targets=list(v+w),asks=asks,sham=1)
            u.labels(row)
            out.append(row)
    return out


def contact(q):
    return tuple(sorted(w.lower() for w in u.terms(q)))


def lock():
    fit=list(practice())
    prior={contact(q) for r in u.build("learn") for q in r["asks"]}
    new={contact(q) for group in UNSEEN for q in group}
    labs={contact(q) for group in fit for q in group}
    probes={contact(q) for group in spot.PANELS for q in group}
    assert len(set(itertools.chain(*UNSEEN)))==24
    assert len(new)==21 and not new&(labs|prior|probes)
    assert all(contact(UNSEEN[1][k])==contact(UNSEEN[1][k+3]) for k in range(3))
    assert not labs&probes
    assert max(len(q) for group in fit+list(UNSEEN) for q in group)<=68
    assert all(not set(z)&set(w) for z,w in zip(u.WORDS,u.FRESH))
    assert all(len({contact(q) for q in group})==6 for group in fit)
    return signature([fit,UNSEEN,SALT,[deck(n) for n in ("lesson",*PANELS)]])


def gate(rows):
    b,x,y,z=(rows["new"][m] for m in MODES)
    r=rows["retention"]["paired"]
    return int(y["answers"]>=615 and y["complete"]>=32 and y["complete"]>=b["complete"]+8 and
               y["complete"]>=max(x["complete"],z["complete"])+4 and r["spoiled"]<=15)
