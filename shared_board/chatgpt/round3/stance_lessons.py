"""R3BOUND. Change who should act, keep the names and presented pixels."""
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from choice_world import (TRAIN,OLD,EXTRA,EITHER,CHAT,PLAIN,KNOWN,SHARED,START,END,
    exclude,cards,name,event,screen,words,chars,key,package,Items,digest,REL,
    TEACH,ASK,POINT,DRAW,PLACE,SILENT)
from glyph_world import RELATION

PRACTICE=4608
LEARN=24
HOLD=6

# The old paraphrase sets have been seen. Here we deliberately teach them.
MORE=(
 ("This one's name is {}.","I am naming that {}.","It is {}.","What you see is {}.",
  "I call that one {}.","Give this one the name {}.","That one's called {}.",
  "Can we name this {}?","I want this called {}.","Name it {}."),
 ("Name the one here.","Could you identify it?","What is the name of this one?",
  "What do we call this?","Can you tell me the name of that?","Tell me its name."),
 ("Show me the {}.","Find the one named {}.","Can you locate {}?","Touch {} for me.",
  "Please point to a {}.","Show the location of {}.","Go to {}."),
 ("Show me a picture of {}.","I am asking for a sketch of {}.","Would you paint {}?",
  "Give me a sketch of {}.","I want to see {}.","Show a picture of {}.",
  "Can I see {}?","I need a drawing of {}.","Please sketch {} from memory."),
 ("Put {a} {r} {b} for me.","Make a sketch of {a} {r} {b}.","Show {a} {r} {b} now.",
  "Can I see {a} {r} {b}?","I would like {a} {r} {b}.","I need {a} {r} {b}."),
 ("I don't want a picture of {}.","I never asked you to draw {}.","No need to paint {}.",
  "Please don't show a picture of {}.","We were talking about {}.","I did that myself.",
  "I am not asking for a sketch of {}.","I could paint {} tomorrow.","I just drew {}.",
  "I did not draw {} myself.","Don't try to draw {}.","Do not name the picture {}.",
  "I do not want you to go to {}.","I am wondering about {}.","What if I drew {}?"))
FORMS=tuple(a+b+c+d for a,b,c,d in zip(TRAIN,OLD,EXTRA,MORE,strict=True))
CHOICE=EITHER+("Draw the known shape, {a} or {b}.","{a} or {b}, draw the one you know.",
     "Please draw whichever you know, {a} or {b}.","Can you draw either {a} or {b}?",
     "Choose {a} or {b} to draw.","Can I see {a} or {b}?")
ROLES="dog cat sister brother teacher friend".split()
MUNDANE=("My {u}'s name is {a}.","Actually, my {u} is called {a}.",
 "What is my {u} called?","What is my {u}'s name?","My {u} is called {a}.",
 "Actually, my {u}'s name is {a}.","My {u} is named {a}.","I named my {u} {a}.",
 "My {u} is called {a} now.","My {u}'s name is now {a}.",
 "What did I tell you?","What did I name them again?","Repeat that name.",
 "Their name again?","I get two more pens.","The ball is under the {s} cup.",
 "I swap the {s} cup and the {t} cup.","Is the light on?","The light is off.",
 "I flip the switch.","How many pens do I have?","I have {n} pens.","Is the light off?",
 "My picture is a {p} {g} going {v}.","Where is the ball?","The light is on.",
 "Make it {p}.","Draw my picture.","What is my picture?","What is my name?",
 "Is the lamp on?","Good night.","Hello.","Thank you.","Where do I live?",
 "I left a book by the {m}.","The {m} is on the map.","I remember the {m}.",
 "I saw the {m} on the street.","What about the {m}?","I want to talk about my picture.")
SIDE="right left middle".split()
SIZE="medium tiny small big".split()
FORM=("line","left hook","right square","zigzag","left corner")
AXIS="up down left right".split()
NUMBER="two three four five six seven".split()
NAMES=("river stone door jacket note window boat key house sun land moon hill park "
       "garden field ship arch wall fruit chair bus marker cloud badge pen road").split()+KNOWN
DENY=("Don't call my {u} {d}.","My {u} is not named {d}.","I did not call my {u} {d}.",
 "My {u} isn't called {d}.","My {u} isn't named {d}.","My {u} has never been named {d}.",
 "My {u}'s name is not {d}.","I never called my {u} {d}.","What if I called my {u} {d}?",
 "I was thinking of naming my {u} {d}.","I might name my {u} {d}.",
 "Don't change the name of my {u} to {d}.","Never call my {u} {d}.",
 "I could name my {u} {d}.","I am not naming my {u} {d}.","I didn't name my {u} {d}.",
 "My {u} was never called {d}.","I wonder if I should call my {u} {d}.")
DENY_SHOW=("This isn't called {d}.","I am not naming this one {d}.","It is not a {d}.",
 "I never called this one {d}.","That isn't a {d}.","I might call it {d}.",
 "What if I name it {d}?","This one won't be named {d}.","This name is not {d}.",
 "I don't call it {d}.","I am not calling it {d}.","I did not name it {d}.")
PREFIX=("Don't","Do not","Please don't","Please do not","Never","I won't","I might",
 "I could","I can","I did not","I've seen someone","I never asked you to","I will",
 "I was going to","I am about to","I am going to","I want to talk about how to",
 "We were talking about how to","I am not going to","I saw someone","I didn't",
 "I don't want you to","I do not want to","Don't try to","We could","What if I",
 "I never wanted you to","There's no reason to","I haven't asked you to")
RENAME=("call this one {d}","name this {d}","give this the name {d}","name it {d}",
        "change its name to {d}","call this {d}","call that one {d}")
SEE=("find {a}","locate {a}","point to {a}","point at {a}","go to the {a}",
     "show me where {a} is","touch {a}","find the {a}","point to the {a}")
INK=("sketch {a}","draw the {a}","paint {a}","draw {a}","show a picture of {a}",
     "draw a picture of {a}","make a picture of {a}","show me {a}","sketch a {a}")
TWO=("put {a} {r} {b}","make {a} {r} {b}","place {a} {r} {b}","paint {a} {r} {b}",
     "draw {a} {r} {b}","show {a} {r} {b}","sketch {a} {r} {b}")
LEAD=("Don't wait,","No need to wait,","Do not wait,","I changed my mind,",
      "Please don't hesitate,","I am ready,","I didn't ask you to wait,","Don't delay,")


def vocabulary():
    known=set()
    for fmt in (*sum(FORMS,()),*CHOICE,*CHAT,*PLAIN,*START,*END,*MUNDANE,*ROLES,
                *SIDE,*SIZE,*FORM,*AXIS,*NUMBER,*NAMES,*DENY,*DENY_SHOW,*PREFIX,
                *RENAME,*SEE,*INK,*TWO,*LEAD,*sum(REL,()),"myself now here later"):
        known.update(key(chars(t)) for t in words(re.sub(r"[{][a-z]?[}]","",fmt)))
    assert all(key(chars(t)) in known for t in SHARED)
    return sorted(known)


def fit(text):
    z=words(text)
    return len(z)<=16 and len(text)<=80 and max(map(len,z))<=12


def positive(r,templates,*names,rel=""):
    for _ in range(100):
        fmt=r.choice(templates)
        if len(names)>1:
            s=fmt.format(a=names[0],b=names[1],r=rel)
        else:
            s=fmt.format(*names)
        u=r.random()
        prefix=r.choice(LEAD) if u<.12 else (r.choice(START) if u<.4 else "")
        after=r.choice(END) if r.random()<.23 else ""
        if prefix:
            s=prefix+" "+s[0].lower()+s[1:]
        if after:
            s=s[:-1]+" "+after+s[-1]
        if fit(s):
            return s
    raise ValueError("positive examples")


def lesson(seed,n=PRACTICE):
    vocab=set(vocabulary())
    seen=set(exclude())
    r=random.Random(421153+seed)
    eye=random.Random(830003+seed)
    samples=[]
    for _ in range(n):
        labels=[]
        while len(labels)<5:
            word=name(r,seen,False,r.randint(3,9))
            if key(chars(word)) not in vocab:
                labels.append(word)
        for i,word in enumerate(r.sample(NAMES,r.choice((0,0,1,2,3,4,5)))):
            labels[i]=word
        assert not set(labels)&set(SHARED)
        a,b,c,d,e=labels
        row=[]
        scene=lambda:screen(r,[0,1,2])
        for j,q in enumerate(labels[:3]):
            row.append(event(positive(r,FORMS[0],q),TEACH,scene(),j,q,terms=(q,)))
        i,j=r.sample(range(3),2)
        x,y=labels[i],labels[j]
        sample=lambda:screen(r,[i,j,3])
        row.append(event(positive(r,FORMS[1]),ASK,sample(),i,x))
        row.append(event(positive(r,FORMS[2],x),POINT,sample(),answer=x,find=i,terms=(x,)))
        row.append(event(positive(r,FORMS[3],x),DRAW,answer=x,plan=[(4,i)],terms=(x,)))
        for direction in r.sample(range(4),2):
            p,q=RELATION[direction]
            order=positive(r,FORMS[4],x,y,rel=r.choice(REL[direction]))
            row.append(event(order,PLACE,answer=x,plan=[(p,i),(q,j)],terms=(x,y)))
        row.append(event(positive(r,FORMS[1]),ASK,sample(),3))
        how=r.choice((POINT,DRAW))
        row.append(event(positive(r,FORMS[2 if how==POINT else 3],d),how,
                         sample() if how==POINT else None,terms=(d,)))
        pair=r.choice(([x,d],[d,y]))
        row.append(event(positive(r,FORMS[4],*pair,rel=r.choice(r.choice(REL))),PLACE,terms=pair))
        for order in ([x,d],[d,x],[d,e]):
            give=x if x in order else ""
            row.append(event(positive(r,CHOICE,*order),DRAW,answer=give,
                             plan=[(4,i)] if give else [],terms=order))
        for _ in range(3):
            s,t=r.sample(SIDE,2)
            text=r.choice(MUNDANE).format(u=r.choice(ROLES),s=s,t=t,p=r.choice(SIZE),
                  g=r.choice(FORM),v=r.choice(AXIS),n=r.choice(NUMBER),a=d,m=r.choice(NAMES))
            row.append(event(text,SILENT,scene() if r.random()<.35 else None))
        row.append(event(r.choice(CHAT+PLAIN).format(e),SILENT))
        row.append(event(r.choice(DENY).format(u=r.choice(ROLES),d=d),HOLD))
        row.append(event(r.choice(FORMS[5]).format(x),HOLD,sample(),i if r.random()<.6 else None))
        for category in (INK,SEE,TWO,RENAME):
            for _ in range(80):
                body=r.choice(category)
                head=r.choice(PREFIX)
                extra=r.choice((" myself"," later"," now","")) if r.random()<.2 else ""
                fmt=head+" "+body+extra+("?" if head.startswith("What if") else ".")
                if category is RENAME and r.random()<.5:
                    fmt=r.choice(DENY_SHOW)
                text=fmt.format(a=x,b=y,r=r.choice(r.choice(REL)),d=d)
                if fit(text):
                    break
            row.append(event(text,HOLD,sample() if category is SEE or category is RENAME else None,
                             i if category is RENAME else None))
        assert len(row)==LEARN
        samples.append(row)
    return samples,np.stack([cards(eye,False) for _ in range(n)])


if __name__=="__main__":
    torch.set_num_threads(1)
    print(len(vocabulary()),"words")
    for seed in (1,2,3):
        rows,_=lesson(seed)
        print(seed,len(rows),len(rows[0]),len(set(e.text for row in rows for e in row)))
