"""R3Y. A named focus, unrelated lines and two subject-free follow-ups."""
import random
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_train import PEOPLE,ROLES,INTRO,CHANGE,TRAIN,MORE,FOLLOW
from timed_test import WORDS,FIX,ASK,FIRST,EDIT,NEW,OLD,settings,instructions
from transfer import signature

INTRO2=(
    "By the way, my {} is named {}.", "I've given my {} the name {}.",
    "I'm calling my {} {}.", "As for my {}, I call them {}.",
    "Let me introduce my {}, {}.", "When I say my {}, that means {}.",
    "Just remember that my {} is called {}.", "Please note my {} goes by {}.",
)
EDIT2=(
    "Actually my {} now goes by {}.", "Please change my {} to {}.",
    "I made a mistake. My {} is {}.", "My {} should be called {} now.",
    "Quick correction, I named my {} {}.", "From now on, I call my {} {}.",
    "I meant to call my {} {}.", "The new name for my {} is {}.",
)
ASK2=(
    "Which name did I pick for my {}?", "Who was my {} again?",
    "Can you tell me what I call my {}?", "Remind me of the name of my {}.",
    "My {} is called what?", "Tell me what my {} is called.",
    "What about my {}'s name?", "What name did I tell you for my {}?",
)
MORE_ASK=(
    "Could you repeat the name?", "Which name was that?", "And what was their name?",
    "What did I say their name was?", "Do you remember that name?", "The name, please?",
    "Can you say the name again?", "What was their name again?",
    "Remind me what they are called.", "Tell me their name once more.",
    "What name was it?", "What do I call them?", "I'd like that name again.",
    "Who were we talking about?", "I forgot the name. What was it?", "That name again?",
)
OUTSIDE="Zavi Kavi Nessa Dotty Pevo Xandy Runa Qira Veli Corin Tovi Olla Binny Willa Hux Pori".split()
OTHER=(
    ("Thank you.","You are welcome."),("Hello.","Hello!"),("How are you?","I am well, thank you."),
)
SALTS=(131171,709879,738043,680941,906323)
TWIN=(491237,695071)
assert not set(INTRO2+EDIT2)&set(WORDS+FIX+INTRO+CHANGE+MORE+FIRST+EDIT)
assert not set(ASK2)&set(ASK+TRAIN+NEW+OLD)
assert not set(MORE_ASK)&set(FOLLOW)
assert not set(PEOPLE)&set(OUTSIDE)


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


def twins(seed,kind,n=64,follow=MORE_ASK,outside=OUTSIDE):
    r=random.Random(seed)
    examples=[[],[]]
    for j in range(n):
        roles=r.sample(ROLES,2)
        names=r.sample(outside if kind=="invented" else PEOPLE[24:],4)
        spell=lambda word:word.lower() if kind=="lower" else word
        facts=[f"{job}'s name is {name}." for job,name in zip(roles*2,names,strict=True)]
        shared=[(f"My {job}'s name is {spell(names[i])}.","Okay, your "+facts[i],"tell",0)
                for i,job in enumerate(roles)]
        ask=r.sample(follow,2)
        lines=r.sample(OTHER,3)
        for i,role in enumerate(roles):
            examples[i].append([
                *shared,
                (f"What is my {role}'s name?","Your "+facts[i],"focus",2-i),
                *((s,a,"social",0) for s,a in lines),
                (ask[0],"Your "+facts[i],"first",6-i),
                (f"Actually, my {role}'s name is {spell(names[i+2])}.","Okay, your "+facts[i+2],"edit",0),
                (ask[1],"Your "+facts[i+2],"revised",1)])
        assert [k for k in range(9) if examples[0][-1][k][0]!=examples[1][-1][k][0]]==[2,7]
    return examples[0]+examples[1]


def panels(salts=SALTS,extra=pressure2):
    groups,meta=settings(salts[:3])
    data=dict(zip(("five","mixed","two"),groups,strict=True))
    data.update(instructions=instructions(salts[3]),pressure=extra(salts[4],False),
                lower=extra(salts[4],True))
    return data
