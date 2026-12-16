"""R3YR. A fuller sensory lesson for the model with local release."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic import Listen,LEN,COPY,TERM,ABC,encode,vocabulary,words,size
from topic_train import (PEOPLE,ROLES,INTRO,CHANGE,MORE,TRAIN,FOLLOW,unrelated,nonsense,
                         LENGTH,BATCH,objective,surfaces,train,restore)
from reference import generator

CODE="R3YR"
STEPS=2600
SPAN=LEN
SHORT=("{}?","{} again?","And {}?","Which name for {}?","What was {} called?",
       "Tell me about {}.","What about {}?","{}'s name, please.")
SHORT_TELL=("{} is {}.","{} was named {}.","{} goes by {}.","A {} called {}.",
            "For {}, it's {}.","The {} is {} now.","{}'s name is {}.")
FOCUS=("Repeat that name.","They are called what?","Was there a name for them?",
       "Please say that name.", "Sorry, what did I call them?", "Did I give a name?",
       "I meant their name.", "I missed it. Could you say it again?",
       "Whose name did I give you?", "I wanted the last name I told you.")
# These withheld names are used for describing a native limitation only.
# Exclude the exact strings from generated practice, including modifiers.
SEALED="Felyn Lasco Avori Zuma Nevi Derni Aven Keval Rolin Nori Jona Oriya Xilla Meyri Teya Quori".split()
HELD={x.lower() for x in PEOPLE[24:]+SEALED}


# The only change to the trained input layer is the curriculum.
Replacement=Listen


@lru_cache(maxsize=1)
def background():
    """Examples that should pass through in the original wording.

    Only the generated practice inputs contribute. The answers, descriptions
    of the test, selected memory and action labels are never supplied.
    """
    world=generator()
    r=random.Random(948215)
    person=re.compile(r"\b("+"|".join(PEOPLE)+r")\b")
    out=[]
    for _ in range(1800):
        for line,*_ in world.Session(r,r.randint(8,24),practice=True).run():
            q=person.sub(lambda m:r.choice(PEOPLE[:24]),line)
            if set(ROLES)&set(w.lower() for w in words(q)) and not q.startswith("I have a "):
                continue
            if len(q)<=80:
                out.append(q)
    out.extend(f"I have a {job}." for job in ROLES for _ in range(90))
    assert not ({w.lower() for line in out for w in words(line)}&HELD)
    return tuple(out)


def inventory():
    lines=list(background())+surfaces()+list(FOCUS)
    lines.extend(x.format(ROLES[0],PEOPLE[0]) for x in SHORT+SHORT_TELL)
    return lines


def fresh(r):
    while True:
        text=nonsense(r)
        if text not in HELD:
            return text


@lru_cache(maxsize=16)
def target(role,tell):
    text=f"My {role}'s name is *." if tell else f"What is my {role}'s name?"
    data=[COPY if c=="*" else ABC[c] for c in text]
    assert len(data)<SPAN
    return data+[0]*(SPAN-len(data))


def example(r):
    role=None
    for _ in range(LENGTH):
        coin=r.random()
        if coin<.34:
            q=r.choice(background()) if r.random()<.80 else unrelated(r)
            yield q,0,TERM,[0]*SPAN
            continue
        follow=coin<.55 and role is not None
        if not follow:
            role=r.choice(ROLES)
        tell=coin>=.71
        pos=TERM
        if tell:
            name=r.choice(PEOPLE[:24]) if r.random()<.32 else fresh(r).capitalize()
            if r.random()<.5:
                name=name.lower()
            form=r.choice(SHORT_TELL if r.random()<.26 else INTRO+CHANGE+MORE)
            q=form.format(role,name)
        elif follow:
            q=r.choice(FOLLOW+FOCUS)
        else:
            q=r.choice(SHORT if r.random()<.33 else TRAIN).format(role)
        if not follow and r.random()<.40:
            fields=q.split(" ")
            spot=r.randint(0,max(0,len(fields)-2))
            fields.insert(spot,fresh(r))
            q=" ".join(fields)
        if tell:
            pos=len(words(q))-1-words(q)[::-1].index(name)
        yield q,1,pos,target(role,tell)


def study(r,dev,net,h,n=BATCH):
    group=[x for _ in range(n) for x in example(r)]
    q,a,p,y=zip(*group)
    if h:
        h.update(json.dumps(group,separators=(",",":")).encode())
    _,ids,f=net.encode(encode(q,dev))
    return (ids,f),torch.tensor(a,device=dev,dtype=torch.float32),torch.tensor(p,device=dev),torch.tensor(y,device=dev)


def load(tag,dev):
    return restore(tag,dev,CODE,Replacement)


def check(dev):
    training=inventory()
    keys=vocabulary(training)
    assert not {w.lower() for line in training for w in words(line)} & HELD
    counts=[]
    for f in "CG":
        net=Replacement(f,keys).to(dev)
        counts.append(size(net))
        loss,stats=objective(net,study(random.Random(62149),dev,net,None))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert max(counts)<1.01*min(counts)
    print("paired additions",counts,"vocabulary",len(keys)-1,"background sample",len(background()),flush=True)
    return keys


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tags",nargs="*")
    cli.add_argument("--device",default="cpu")
    op=cli.parse_args()
    torch.set_num_threads(1)
    keys=check(op.device)
    for tag in op.tags:
        assert tag in {f+s for f in "CG" for s in "123"}
        train(tag,op.device,keys,Replacement,study,CODE,STEPS)
