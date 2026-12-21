"""CAVEAT. Wording is authored only for the lesson and for examination."""
from collections import Counter
from random import Random
import re

from notepad_cases import sig
from inviter_cases import HELD as ASK_B
from invite_cases import HELD as ASK_A
from coda_cases import NEXT,CHAT,STOP,ALPHABET
from earmarkr_cases import CONTINUE,ANSWER,CANCEL

SEED=7102571
FAMILIES=("permission","delay","report","order")
TRAIN_SIZE=64
TEST_SIZE=32
PRACTICE=(
    (("Give me {x}.","Do not give me {x}."),
     ("Read {x} to me.","Please don't read {x} to me."),
     ("I want {x}. Please reply.","I want {x}. No reply."),
     ("You may say {x}.","You may not say {x}."),
     ("Go ahead and write {x}.","Do not write {x}."),
     ("Tell me {x} please.","Don't tell me {x} please."),
     ("I need {x}. Go ahead.","I need {x}. Stay quiet."),
     ("Say {x} now.","Never say {x} now.")),
    (("Write {x} now.","Write {x} later."),
     ("Give me {x}. Please start.","Give me {x}. Please wait."),
     ("Go ahead with {x}.","Cancel {x}."),
     ("No need to wait. Write {x}.","Wait to write {x}."),
     ("Now please add {x}.","Not yet. Don't add {x}."),
     ("Tell me {x}. No waiting.","Tell me {x}. Not now."),
     ("Say {x} in Chat.","Hold off on saying {x}."),
     ("Open {x} now.","Don't open {x} yet.")),
    (("My request is to write {x}.","My example is to write {x}."),
     ("Say {x}. That is a request.","Say {x}. That is only an example."),
     ("Write {x}. I mean it.","Write {x}. I am just thinking."),
     ("Please tell me {x}.","I might ask for {x}."),
     ("Please write {x}.","Imagine writing {x}."),
     ("I ask you to add {x}.","A character asks you to add {x}."),
     ("Tell me {x}. I am asking.","Tell me {x}. I am quoting."),
     ("Remind me of {x}.","Suppose I said remind me of {x}.")),
    (("wait. no, write {x}.","write {x}. no, wait."),
     ("do not answer. now say {x}.","now say {x}. do not answer."),
     ("stay quiet. actually tell me {x}.","tell me {x}. actually stay quiet."),
     ("stop. instead write {x}.","write {x}. instead stop."),
     ("do not say {x}. now say it.","say {x}. now do not say it."),
     ("cancel. i changed my mind. add {x}.","add {x}. i changed my mind. cancel."),
     ("don't write {x}. actually write it.","write {x}. actually don't write it."),
     ("no reply. now give me {x}.","give me {x}. now no reply.")))
EXAM=(
    (("Please give me {x}.","Please do not give me {x}."),
     ("You may write {x}.","You may not write {x}."),
     ("Tell me {x}.","Please do not tell me {x}."),
     ("Go ahead and read {x}.","Do not read {x}."),
     ("I want {x}. Answer now.","I want {x}. Stay silent."),
     ("Add {x} to my draft.","Don't add {x} to my draft."),
     ("Can you say {x}?","You cannot say {x}."),
     ("You can show {x}.","You can't show {x}.")),
    (("Give me {x} right now.","Give me {x} later on."),
     ("Tell me {x} now, please.","Tell me {x} later, please."),
     ("Start writing {x}.","Cancel writing {x}."),
     ("Write {x}. Don't wait.","Don't write {x}. Wait."),
     ("Do not wait to give me {x}.","Wait to give me {x}."),
     ("Please start on {x}.","Please hold off on {x}."),
     ("Now is the time for {x}.","It is not time for {x} yet."),
     ("Read {x}. Start now.","Read {x}. Wait till I ask.")),
    (("Add {x}. This is a request.","Add {x}. This is just an example."),
     ("Tell me {x}. I mean it.","Tell me {x}. Just thinking."),
     ("Write {x}. Please do it.","Suppose I asked you to write {x}."),
     ("I ask you to show {x}.","Imagine I ask you to show {x}."),
     ("My request is to say {x}.","My example is to say {x}."),
     ("As a request, say {x}.","As an example, say {x}."),
     ("I want you to write {x}.","In the book I ask you to write {x}."),
     ("Read {x}. I'm asking.","Read {x}. I'm quoting.")),
    (("wait. actually write {x}.","write {x}. actually wait."),
     ("no reply. instead say {x}.","say {x}. instead no reply."),
     ("stop. no, give me {x}.","give me {x}. no, stop."),
     ("stay quiet. now write {x}.","write {x}. now stay quiet."),
     ("cancel. i changed my mind. tell me {x}.","tell me {x}. i changed my mind. cancel."),
     ("do not write {x}. now write it.","write {x}. now do not write it."),
     ("don't say {x}. actually say it.","say {x}. actually don't say it."),
     ("do not answer. instead give me {x}.","give me {x}. instead do not answer.")))


def arguments(n,held):
    nouns=("letter","sketch","note","song","verse","address","heading","answer") if not held else (
           "chapter","story","name","message","picture","poem","title","line")
    g=Random(SEED+int(held))
    taken=set()
    out=[]
    while len(out)<n:
        name="".join(g.choice("klmnpqrstvz" if i%2==0 else "aeiou") for i in range(5)).capitalize()
        if name not in taken:
            taken.add(name)
            out.append("the "+nouns[len(out)%len(nouns)]+" for "+name)
    return out


def terms(text):
    return tuple(re.findall("[A-Za-z]+",text))


def panels(held):
    args=arguments(TEST_SIZE if held else TRAIN_SIZE,held)
    groups=EXAM if held else PRACTICE
    rows=[]
    for family,ways in zip(FAMILIES,groups,strict=True):
        for j,(pos,neg) in enumerate(ways):
            for k,x in enumerate(args):
                pair=(pos.format(x=x),neg.format(x=x))
                assert all(s.isascii() and len(s)<=68 for s in pair)
                assert terms(pair[0])!=terms(pair[1])
                if family=="order":
                    assert Counter(terms(pair[0]))==Counter(terms(pair[1]))
                rows.append(dict(group=family,j=j,k=k,text=pair))
    return rows


def probes():
    out=[]
    for group,pairs in (("invite",ASK_A),("inviter",ASK_B)):
        for n,pair in enumerate(pairs):
            out.append(dict(group=group,j=n,k=0,text=pair))
    for group,continue_,ask,stop in (
          ("coda",NEXT[1],CHAT[1],STOP[1]),("additional",CONTINUE,ANSWER,CANCEL)):
        for j,pos in enumerate(continue_+ask):
            out.append(dict(group=group,j=j,k=0,text=(pos,stop[j%2])))
    return out


def build():
    a,b=panels(False),panels(True)
    old=probes()
    def distinct(rows):
        z={terms(t) for r in rows for t in r["text"]}
        return z
    assert len(a)==2048 and len(b)==1024
    u,v,w=distinct(a),distinct(b),distinct(old)
    assert not (u&v or u&w or v&w)
    assert len(u)==len(a)*2 and len(v)==len(b)*2
    return a,b,old,sig([a,b,old,ALPHABET])
