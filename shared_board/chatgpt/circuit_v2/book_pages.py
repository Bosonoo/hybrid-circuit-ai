"""Synthetic *teaching* examples for the two-window writing experiment.

A learner has to decide what to say, where to put it and whether a later
question needs another look. Teacher only. No access from the acting model.
"""
from collections import Counter
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_facing import journey,phrase,long_example
from book_bookmark import (generate,encode,ROOT,Tokenizer,pad,book_switch,
                           Frame,COLOURS,BOT)
from scrap_cases import cases,marker,ITEMS,NAMES
import bookmark_cases
import margin_cases

SALT=80125723
NOUNS=ITEMS+"boat rope clock stick flower stone star wheel seed bike bowl pen ball leaf picture".split()
PEOPLE=NAMES+"Will May Leo Tom Ken Kim Pip Zoe Nell Mat Dan Emma Sam Pam Iris Ana Ann Eva Lee Ali".split()
PROMPTS=[
    "Make up a two sentence story in {pane} about {n} and a {c} {o}.",
    "Write a story in two sentences in {pane}. Include {n} and a {c} {o}.",
    "Go to {pane}. Write two sentences of a story about {n} with the {c} {o}.",
    "In {pane} tell a short story with {n} and a {c} {o}.",
    "In {pane}, tell me a tiny story about a {c} {o} and {n}.",
    "Please use {pane} to write about {n} and a {c} {o} in two sentences.",
    "Open {pane}. Make a little tale with {n} and a {c} {o}.",
    "Tell a story about {n} and the {c} {o}. Use two sentences in {pane}.",
    "Write a two sentence tale in {pane} about {n} with the {c} {o}.",
    "Use {pane} to make a story. The character is {n} and the object is a {c} {o}."]
FIND=["found","picked up","saw","painted","got","made","had"]
PLACES=["in the park","in the rain","by a tree","one morning","at the fair",
        "behind the house","on a walk","at school","one fine day","near home"]
OPEN=[
    "{n} {f} a {c} {o} {p}.","{n} once {f} a {c} {o}.",
    "The {c} {o} was a gift for {n}.","{n} left a {c} {o} {p}.",
    "One day {n} {f} a {c} {o} {p}.","{n} had a small {c} {o}.",
    "A {c} {o} lay {p} and {n} saw it.","There was a {c} {o} near {n}.",
    "{n} found an old {c} {o} {p}.","{n} made a {c} {o} for a friend."]
END=[
    "A dog took it and ran off.","The wind blew it into the pond.",
    "A friend helped bring it home.","A bird took it to its nest.",
    "{n} gave it to a child who smiled.","A kind old man brought it back.",
    "A friend found it and gave it back to {n}.","{n} shared it with a new friend.",
    "A little cat hid it under the bed.","A child carried it home before the rain came.",
    "{n} took it to a friend in town.","{n} ran to show it to the others.",
    "That night it grew as tall as a tree.","Everyone smiled when {n} came back with it.",
    "A rabbit carried the {o} away.","{n} held the {o} until the rain stopped.",
    "The {o} fell and {n} picked it up.","They put it away before the rain came.",
    "{n} put the {o} on a shelf and went to bed.","The {o} came to life and danced."]
ASK=["What is the {q} in {note}? Only the {q} in {chat}.",
     "Tell me just the {q} in {chat} after you read the story in {note}.",
     "Look at {note}. Tell me the {q} in {chat}.","Read the story in {note}. In {chat} give only the {q}.",
     "Please check {note}. Say the {q} in {chat}.","Open {note}. What was the {q}? Answer in {chat}.",
     "Go back to {note}. Type the {q} from the story in {chat}.",
     "After reading {note}, say only the {q} in {chat}."]
WAIT=["Wait before making a story with {n} and the {c} {o}.",
      "I want a story about {n} and the {c} {o} later. Do not type anything.",
      "Don't write in {pane} about {n} and the {c} {o} now. Just wait.",
      "Please wait. No story about {n} and the {c} {o} yet.",
      "Do not start a story with {n} and a {c} {o}. Wait for me."]
TALK=["Talk about a possible story with {n} and a {c} {o} in chat. Do not edit.",
      "Discuss a story idea about {n} and a {c} {o} in {chat}.",
      "Could {n} be in a story with a {c} {o}? Just discuss it in {chat}.",
      "We could write about {n} and the {c} {o}. Only talk about it in chat.",
      "I might want a tale about {n} with a {c} {o}. Say what you think in {chat}."]
IDEAS=["Maybe {n} could find the {o}.","What if {n} lost the {o}?",
       "I think {n} could share the {o}.","The {c} {o} could be a gift.",
       "What if the {o} could fly?","It could be a story about {n} and a friend."]


BANNED={(v["name"],v["colour"],v["item"]) for v in cases()}


def episode(r):
    while True:
        n,c,o=r.choice(PEOPLE),r.choice(COLOURS),r.choice(NOUNS)
        if (n,c,o) not in BANNED:
            break
    a=r.choice(OPEN).format(n=n,c=c,o=o,f=r.choice(FIND),p=r.choice(PLACES))
    b=r.choice(END).format(n=n,c=c,o=o)
    return dict(n=n,c=c,o=o),a+" "+b


def lesson(r,initial=None):
    z=r.randrange(4) if initial is None else initial
    note,chat=r.choice(pad.NOTES),r.choice(pad.CHAT)
    key,story=episode(r)
    page=["",""]
    history=[]
    views=[]
    def say(text,reply,dest,look=False):
        nonlocal z
        if dest<0:
            steps=[Frame(BOT,z,"")]
        else:
            steps=journey(z,page,dest,look,r.random()<.1)
            z=steps[-1].view
            page[dest]+=reply
        history.extend((("user",text),("assistant",reply)))
        views.append(steps)
    v=r.random()
    label="write"
    if v<.10:
        say(r.choice(WAIT).format(pane=note,**key),"",-1)
        return "quiet",history,views
    if v<.20:
        say(r.choice(TALK).format(chat=chat,**key),r.choice(IDEAS).format(**key),0)
        return "consider",history,views
    if v<.29:
        say(r.choice(PROMPTS).format(pane=chat,**key),story,0)
        return "chat",history,views
    if v<.42:
        page[:]=[phrase(r),story]
        label="loaded"
    else:
        say(r.choice(PROMPTS).format(pane=note,**key),story,1)
        if r.random()<.12:
            return "alone",history,views
        if r.random()<.84:
            aside=phrase(r)
            say(r.choice(pad.VERBS).format(chat)+": "+aside,aside,0)
    k=r.random()
    if k<.15:
        page[1]=""
        label+="_empty"
    elif k<.54:
        key,page[1]=episode(r)
        label+="_swap"
    who=r.randrange(2)
    what=r.choice(("name","person's name","character's name","name of the character") if who
                  else ("colour","colour of the object","colour word","object colour"))
    q=r.choice(ASK).format(note=note,chat=chat,q=what)
    ans=key["n" if who else "c"]+"." if page[1] else "Empty."
    say(q,ans,0,True)
    return label+("_name" if who else "_colour"),history,views


def samples(group,counts):
    if group!="pages":
        raise ValueError(group)
    r=Random(SALT)
    old=generate(r)
    reject=book_switch.exclusions()
    avoid={row[k].lower() for row in cases() for k in ("write","interrupt","shade","who","wait","discuss","other","loaded")}
    for kind in (bookmark_cases,margin_cases):
        avoid.update(row[k].lower() for row in kind.cases() for k in ("write","interrupt","colour","copy","note","aside"))
    avoid.update(q.lower() for row in pad.held() for q in row[0])
    avoid.update(q.lower() for q in pad.WAITS)
    while True:
        f=r.random()
        if f<.20:
            k,v,p=next(old)
            k="short_"+k
        elif f<.32:
            k,v,p=long_example(r)
            k="list_"+k
        else:
            k,v,p=lesson(r)
        if (any(text.lower() in avoid or (role=="user" and len(text)>95)
                or (role=="assistant" and len(text)>128) for role,text in v)
            or reject(v) or any(event.light.lower() in avoid for steps in p for event in steps)):
            counts["removed"]+=1
            continue
        counts[k]+=1
        yield pad.Visit(v,p)


if __name__=="__main__":
    from book_mix import make
    print(marker(),flush=True)
    make("pages",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),8000000,sampler=samples,encoder=encode)
