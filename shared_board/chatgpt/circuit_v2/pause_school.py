"""Simulated owner's practice, held-out questions and keyed answers.

The recurrent transition never imports this module or receives line IDs.
"""
from itertools import product
import numpy as np
from two_school import PIGMENTS,DOORS


TRAIN=15311511
CHECK=15331517
DEV=(15351529,15371533)
FRESH=(15391539,15411547)
ASK=("What about a {colour} {noun}?",
     "How would a {colour} {noun} look?",
     "What if the {noun} was {colour}?")
# Indefinite articles are adjusted below for grammar.
YES=("Yes, use it.","Yes, make that change.","Use that colour.")
KEEP=("No, keep the original.","Keep the first colour.","No, leave it as planned.")
REPORT=("What colour did you use?","Which colour did you use?","What was the second colour?")
WAIT=("Wait.","I have not decided.","Please hold on.","Let me think.")
NEG=("Yes, use it?","Use that colour?","Yes, do not use it.","Use it, yes.",
     "Never use that colour.","Yes, make that change?","Make that change, yes.","No.")
NOVEL=("Would {colour} work for the {noun}?","How about the {noun} in {colour}?")
ALTYES=("Yes, go ahead.","Please change it.")
ALTKEEP=("Keep the old one.","I prefer the original.")


def line(f,j,k):
    colour=PIGMENTS[j]
    noun=DOORS[k]
    text=f.format(colour=colour,noun=noun)
    if colour[0] in "aeiou":
        text=text.replace(" a "+colour," an "+colour)
    assert len(text)<=47
    return text


def answer(role,j):
    colour=PIGMENTS[j]
    if role==0:
        return f"Shall I use {colour} instead?"
    if role==1:
        return f"I used {colour}."
    raise ValueError(role)


def prompts(part):
    # Every held test pairs a familiar colour with a door noun in a new way.
    forms=NOVEL if part=="new" else ASK
    rows=[(line(f,j,k),0,j,k) for f,j,k in product(forms,range(10),range(4))
                        if ((j+k)%4==0)==(part!="train")]
    other=(ALTYES,ALTKEEP,REPORT) if part=="new" else (YES,KEEP,REPORT)
    rows.extend((s,i,-1,-1) for i,items in enumerate(other,1) for s in items)
    if part!="train":
        rows.extend((s,-1,-1,-1) for s in (*WAIT,*NEG))
    return rows
