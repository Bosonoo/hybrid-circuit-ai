"""Simulator and split for a single memory permission. No renderer required."""
import random
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w

SEED=678131
PRACTICE=624507
TASKS=("first","keep","change","deny","imagine","question")
# Letters and phrases on the left recur in different positions on the right.
TRAIN=(w.REAL+("This is true, ","Please remember that ","Now, "),
       w.DENY+("This is false, ","Please ignore ","Do not accept "),
       w.WAIT+("Just imagine ","Pretend ","Suppose now "))
UNSEEN=(("Now remember that ","It is true that ","Please remember, "),
        ("Ignore that, ","Do not believe that ","Please ignore that "),
        ("Imagine now ","Pretend that ","Just suppose "))


def generate(seed,count=12288):
    # All six plans get comparable prefixes. Zero information for a first
    # statement about the relevant object is represented by unrelated facts.
    r=random.Random(seed+PRACTICE)
    for i in range(count):
        a,b,c,d,e,f,u,v=r.sample(w.PRACTICE,8)
        x,y=r.sample(w.OBJECTS[2:6],2)
        p=(a,b,c,x,x)
        q=(d,e,f,y,y)
        intro=[w.paint(r.choice(w.TRANSFER),*q),w.paint(r.choice(w.KEPT),*q)]
        first=w.paint(r.choice(w.TRANSFER),*p)
        keep=w.paint(r.choice(w.KEPT),*p)
        new=w.paint(r.choice(w.TRANSFER),u,v,c,x,x)
        action=i%6
        # Four prior lines every time, with repeats of a different object as
        # placeholders. The decision itself sees only the next message.
        intro += [first if action!=0 else intro[0],keep if action!=1 else intro[1]]
        r.shuffle(intro)
        if action<2:
            sentence=(first,keep)[action]
        elif action==5:
            sentence=w.paint(r.choice(r.choice(w.Q)),*p)
        else:
            sentence=r.choice(TRAIN[action-2])+new
        quiz=[w.paint(r.choice(t),*p) for t in w.Q]
        gold=(u,v,c) if action==2 else (a,b,c)
        yield np.stack([w.optical(t) for t in intro+[sentence]+quiz]),w.answers(gold),action


def panel(fresh,n=128,length=1024):
    # Same old facts, same corrections, same questions, changed prefixes.
    r=random.Random(SEED)
    examples=[]
    for i in range(n):
        names=r.sample(w.HELD,8)
        rest=tuple(wd for wd in w.HELD if wd not in names)
        x,y=r.sample(w.OBJECTS[2:6],2)
        old=[]
        quiz=[]
        for j,obj in enumerate((x,y)):
            who=(*names[3*j:3*j+3],obj,obj)
            old.extend(w.paint(r.choice(sets),*who) for sets in (w.TRANSFER,w.KEPT))
            quiz.extend(w.paint(r.choice(t),*who) for t in w.Q)
        r.shuffle(old)
        patch=w.paint(r.choice(w.TRANSFER),names[6],names[7],names[2],x,x)
        a=r.randrange(6)
        patch=(UNSEEN[0][a%3] if fresh else TRAIN[0][a])+patch
        noise=[]
        for _ in range(length):
            u,v=r.sample(rest,2)
            event=w.paint(r.choice(w.TRANSFER),u,v,names[2],x,x)
            slot=r.randrange(3)
            row=r.randrange(6)
            if slot==0:
                sentence=w.paint(r.choice(r.choice(w.Q)),u,v,names[2],x,x)
            elif fresh:
                sentence=UNSEEN[slot][row%3]+event
            else:
                sentence=TRAIN[slot][row]+event
            noise.append(w.optical(sentence))
        examples.append((np.stack([w.optical(t) for t in old+quiz+[patch]]),w.answers(names),np.stack(noise)))
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*examples))


def lessons(seed):
    x,y,t=[torch.from_numpy(np.stack(batch)) for batch in zip(*generate(seed))]
    return x,y,t
