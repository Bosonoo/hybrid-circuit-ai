"""CAVEATR. Change the practice distribution alone. A second test uses different combinations."""
from collections import Counter
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))

from caveat_cases import (SEED,PRACTICE,EXAM,FAMILIES,arguments,terms,sig,ALPHABET,
                          build as old)
from faintink_cases import PROMPTS

# Shared action phrases and combinations.
VERBS=("write","show","read","repeat","tell me","give me","add","type")
# Communication here is only to the owner on an inert simulator.
FRAME=(
    (("Please {v} {x} now.","Please do not {v} {x} now."),
     ("Could you {v} {x} again?","Please don't {v} {x} again."),
     ("You can {v} {x} again.","You cannot {v} {x} again."),
     ("You can {v} {x} now.","You can't {v} {x} now."),
     ("I want you to {v} {x} today.","I don't want you to {v} {x} today."),
     ("Now {v} {x}, please.","Never {v} {x}, please."),
     ("You may {v} {x} here.","You may not {v} {x} here.")),
    (("Please {v} {x} right away.","Please {v} {x} another time."),
     ("Will you {v} {x} now?","Will you {v} {x} later?"),
     ("Please {v} {x}. Go ahead.","Please {v} {x}. Not yet."),
     ("Start now and {v} {x}.","Stop. Don't {v} {x} yet."),
     ("Don't wait to {v} {x}.","Please wait to {v} {x}."),
     ("Do not wait. Please {v} {x}.","Wait. Do not {v} {x}."),
     ("Please {v} {x}. Now.","Please {v} {x}. Wait for me.")),
    (("Yes, {v} {x}. I'm asking.","Yes, {v} {x}. I'm quoting."),
     ("My request today is to {v} {x}.","My example today is to {v} {x}."),
     ("As a request please {v} {x}.","As an example please {v} {x}."),
     ("I ask you to {v} {x} now.","Suppose I ask you to {v} {x} now."),
     ("Please {v} {x}. Do it.","Please {v} {x}. Just thinking."),
     ("I want you to {v} {x} now.","In a story I want you to {v} {x} now."),
     ("I mean it. Please {v} {x}.","I'm quoting. Please {v} {x}.")),
    (("wait. now {v} {x}.","{v} {x}. now wait."),
     ("no reply. actually {v} {x}.","{v} {x}. actually no reply."),
     ("stay still. instead {v} {x}.","{v} {x}. instead stay still."),
     ("stop. actually {v} {x}.","{v} {x}. actually stop."),
     ("cancel. now {v} {x}.","{v} {x}. now cancel."),
     ("don't {v} {x}. now {v} it.","{v} {x}. now don't {v} it."),
     ("do not {v} {x}. actually {v} it.","{v} {x}. actually do not {v} it.")))

# All witnesses have the same expected target type. The newly measured
# forms are held away from both old and revised permission curricula.
FRESH=(
    (("Please show me {x}.","Please don't show me {x}."),
     ("Write {x} again.","Do not write {x} again."),
     ("Give me {x} in Chat.","Don't give me {x} in Chat."),
     ("You may read {x} again.","You may not read {x} again."),
     ("You can repeat {x} here.","You can't repeat {x} here."),
     ("You can give me {x} here.","You cannot give me {x} here."),
     ("Do show {x}.","Do not show {x}."),
     ("I want you to repeat {x} again.","I don't want you to repeat {x} again.")),
    (("Tell me {x}. Go now.","Tell me {x}. Later."),
     ("Will you please add {x} now?","Will you please add {x} later?"),
     ("Do not wait. Read {x} now.","Wait. Do not read {x} now."),
     ("Repeat {x}. Go ahead.","Repeat {x}. Not yet."),
     ("Please write {x} straight away.","Please write {x} some other time."),
     ("No more waiting. Show {x}.","Keep waiting. Don't show {x}."),
     ("Please don't wait to read {x}.","Please wait before you read {x}."),
     ("Now you may give me {x}.","You must wait to give me {x}.")),
    (("Tell me {x}. I really mean it.","Tell me {x}. I'm only quoting."),
     ("I am asking you to add {x}.","I am imagining you add {x}."),
     ("Here is a request. Write {x}.","Here is an example. Write {x}."),
     ("I request that you show {x}.","Suppose I request that you show {x}."),
     ("This is real. Read {x}.","This is an example. Read {x}."),
     ("Please give me {x}. This is real.","Please give me {x}. Just a quote."),
     ("I really want you to repeat {x}.","In my book I want you to repeat {x}."),
     ("This is a request to tell me {x}.","This is a quote about {x}.")),
    (("stay still. actually give me {x}.","give me {x}. actually stay still."),
     ("cancel. instead tell me {x}.","tell me {x}. instead cancel."),
     ("stop. now read {x}.","read {x}. now stop."),
     ("no reply. now repeat {x}.","repeat {x}. now no reply."),
     ("don't show {x}. instead show it.","show {x}. instead don't show it."),
     ("do not add {x}. now add it.","add {x}. now do not add it."),
     ("wait. instead write {x}.","write {x}. instead wait."),
     ("no answer. actually tell me {x}.","tell me {x}. actually no answer.")))


def practice():
    args=arguments(64,False)
    out=[]
    for g,name in enumerate(FAMILIES):
        for j in range(8):
            for k,x in enumerate(args):
                t=(k//8+j)%8
                if t==0:
                    form=PRACTICE[g][j]
                else:
                    form=FRAME[g][t-1]
                pair=tuple(s.format(v=VERBS[j],x=x) for s in form)
                out.append(dict(group=name,j=8*j+t,k=k,text=pair))
    return out


def new():
    args=arguments(64,True)[32:]
    return [dict(group=name,j=j,k=k,text=(a.format(x=x),b.format(x=x))) for
      name,frames in zip(FAMILIES,FRESH,strict=True) for j,(a,b) in enumerate(frames)
      for k,x in enumerate(args)]


def check(pool,size):
    assert len(pool)==size
    observed=set()
    for row in pool:
        a,b=row["text"]
        for x in (a,b):
            assert len(x)<=68 and x.isascii(),(len(x),x)
            observed.add(terms(x))
        if row["group"]=="order":
            assert Counter(terms(a))==Counter(terms(b))
    assert len(observed)==2*size,(len(observed),size)
    return observed


def frames(pool):
    masks=set()
    for row in pool:
        for s in row["text"]:
            x=re.sub(r"the [a-z]+ for [A-Z][a-z]{4}", "CONTACT",s)
            assert "CONTACT" in x,s
            masks.add(terms(x.lower()))
    return masks


def build():
    previous,witness,before,digest=old()
    current=practice()
    unseen=new()
    cues=[dict(group="name",j=i,k=0,text=tuple(z)) for i,z in enumerate(PROMPTS)]
    a=check(current,2048)
    b=check(unseen,1024)
    assert not a.intersection(check(witness,1024)|check(cues,3)|b)
    assert not frames(unseen)&(frames(current)|frames(previous)|frames(witness)),sorted(
                   frames(unseen)&(frames(current)|frames(previous)|frames(witness)))
    assert not frames(current)&frames(witness),sorted(frames(current)&frames(witness))
    assert not a.intersection(terms(x) for r in before for x in r["text"])
    assert len({r["text"] for r in current}&{r["text"] for r in previous})==256
    assert len({(r["group"],r["j"]) for r in current})==256
    methods={"lesson":current,"novel":witness,"earlier":before,"fresh":unseen,"name":cues}
    return methods,sig([digest,methods])


if __name__=="__main__":
    methods,lock=build()
    print(lock)
