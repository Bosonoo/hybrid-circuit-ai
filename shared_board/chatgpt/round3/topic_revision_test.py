"""R3YR. Fresh subject-free forms, ordinary held forms and another new style."""
import argparse
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import topic_cases as prior
from topic_cases import (ROLES,PEOPLE,INTRO,CHANGE,TRAIN,MORE,FOLLOW,WORDS,FIX,ASK,FIRST,
                         EDIT,NEW,OLD,settings,instructions,signature)
from topic_revision import SHORT,SHORT_TELL,FOCUS,SEALED,CODE,STEPS
from topic_release import factory,selftest
from topic_test import evaluate
from topic_report import report

SALTS=(331507,844087,568091,615869,290211)
TWIN=(302999,104729)
INTRO2=(
    "By the way I call my {} {}.", "I have a {} named {}.",
    "You should know my {} as {}.", "You might remember my {} as {}.",
    "I wanted to introduce my {}. The name is {}.", "I chose the name for my {}. It's {}.",
    "My {} has a name. It's {}.", "So you know, my {} is {}.",
)
EDIT2=(
    "Sorry, it's my {} I call {}.", "A new name for my {}, {}.",
    "Can you change my {}'s name to {}?", "Wait, make that my {} is called {}.",
    "My {} is now named {}.", "Please remember my {} goes by {} now.",
    "Update my {}. The name is {}.", "I changed what I call my {} to {}.",
)
ASK2=(
    "Can you say what my {} is called?", "I've forgotten what I named my {}.",
    "My {} has what name?", "What was it I called my {}?",
    "Can I have my {}'s name again?", "Remind me what I call my {}.",
    "What's that name for my {}?", "What did I give as my {}'s name?",
)
MORE_ASK=(
    "Tell me that name once more.", "Which name did you just say?", "Who was that again?",
    "Could I hear the name?", "Sorry, what was the name?", "Can you recall their name?",
    "I'd like to know what I called them.", "What were they named?",
    "Say what they're called again.", "What did we name them?",
    "May I hear that name again?", "I missed their name.", "Tell me what I called them.",
    "I need to hear the name again.", "Just the name again, please.", "What was the last name I gave you?",
)
assert not set(INTRO2+EDIT2)&set(WORDS+FIX+INTRO+CHANGE+MORE+FIRST+EDIT+
                                 prior.INTRO2+prior.EDIT2+SHORT_TELL)
assert not set(ASK2)&set(ASK+TRAIN+NEW+OLD+prior.ASK2+SHORT)
assert not set(MORE_ASK)&set(FOLLOW+prior.MORE_ASK+FOCUS)


def pressure2(seed,lower):
    r=random.Random(seed)
    stories=[]
    for j in range(64):
        role,absent=r.sample(ROLES,2)
        x,y=r.sample(PEOPLE[24:],2)
        q,p,w=r.sample(ASK2,3)
        a,b=[f"{role}'s name is {z}." for z in (x,y)]
        stories.append([
            (INTRO2[j%8].format(role,x.lower() if lower else x),"Okay, your "+a,"intro",0),
            (q.format(role),"Your "+a,"first",1),
            (EDIT2[j//8].format(role,y.lower() if lower else y),"Okay, your "+b,"edit",0),
            (w.format(absent),"I don't know.","missing",0),
            ("Thank you.","You are welcome.","social",0),
            (p.format(role),"Your "+b,"recall",3)])
    return stories


def worlds(salt,style):
    return prior.twins(salt,style,follow=MORE_ASK,outside=SEALED)


def groups():
    return prior.panels(SALTS,pressure2)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--seed",nargs="+",type=int)
    cli.add_argument("--report",action="store_true")
    arg=cli.parse_args()
    torch.set_num_threads(1)
    if arg.check:
        selftest(arg.device)
    for seed in arg.seed or []:
        evaluate(seed,arg.device,CODE,factory,groups,worlds,SALTS,TWIN,STEPS)
    if arg.report:
        report(CODE,groups,worlds,SALTS,TWIN,STEPS)
