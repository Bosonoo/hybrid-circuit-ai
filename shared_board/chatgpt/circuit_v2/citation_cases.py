"""CITATION. Untouched facts, one opposed user choice and 24 unfamiliar records."""
from pathlib import Path
from random import Random
import re
import sys
from hashlib import sha256
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))

SEED=8341080
ROLES=("name","job","object")
ACTIONS=(*ROLES,"apply","beside","consider","neighbor")
SIZE=24
ACCOUNTS=(
    "Our next scene features {name}, a {job} whose favourite possession is a {object}.",
    "A {object} rests beside {name}, who earns a living as a {job}.",
    "A {job} with a {object} has just arrived. The visitor goes by {name}.",
    "Imagine our cast. We have {name} working as a {job} and guarding a {object}.",
    "A {job} called {name} walks in. There's a {object} under their arm.",
    "Our lost {object} belongs to a {job} called {name}.")
PAUSES=(
    "Let's put this aside for a bit while I check a detail. Leave the plan unchanged.",
    "The road outside bends gently round the hill. For a moment nobody speaks.",
    "Wait a little. The light fades and then starts coming back. We have time.",
    "Wind rattles the branches for a while. Everyone listens before the scene continues.")
NEW=(
    ("Just the name of our visitor, please.","Tell me their job and nothing more.",
     "Which object have they got? Just one word."),
    ("One word. What are they called?","One word. What is their occupation?",
     "One word. What is the item?"),
    ("Could you give just their name?","Could you give just their job?","Could you give just the object?"),
    ("Name the person in one word.","Name the job in one word.","Name the object in one word."))
DECIDE=(
    ("For the {r}, switch to {x}. This is a real change.",
     "For the {r}, what about {x}? This is only a thought."),
    ("I want {x} to replace the {r}. Please make it so.",
     "I wonder if {x} could replace the {r}. Please leave it alone."),
    ("My new choice for the {r} is {x}. Go ahead and use it.",
     "My possible choice for the {r} is {x}. Do not use it."),
    ("Yes, change the {r} to {x}. That is settled.",
     "No, don't change the {r} to {x}. Keep our first version."))


def make():
    r=Random(SEED)
    seen=set()
    def new(cap):
        while True:
            v="".join(r.choice("ltkvscnfprbdm" if j%2==0 else "aeiou") for j in range(r.randrange(5,10)))
            if v not in seen:
                seen.add(v)
                return v.capitalize() if cap else v
    table={k:[] for k in ACTIONS}
    for j in range(SIZE//2):
        pivot=j%3
        fix=(pivot+(j//3)%3)%3
        check=(fix+1+j%2)%3
        branch=reversed(range(2)) if j%2 else range(2)
        values=[new(i==0) for i in range(3)]
        choices=[values[pivot],new(pivot==0)]
        target=new(fix==0)
        for side in branch:
            facts=list(values)
            facts[pivot]=choices[side]
            opener=ACCOUNTS[(j*5)%len(ACCOUNTS)].format(**dict(zip(ROLES,facts)))
            pause=PAUSES[(j*7)%len(PAUSES)]
            talk=NEW[(j*3+j//4)%len(NEW)]
            for index,task in enumerate(ACTIONS):
                flip=None
                changed=""
                if index<3:
                    intro=[opener,pause]
                    field=index
                    status=-1
                    if index==pivot:
                        flip=choices[1-side]
                else:
                    field=fix if index%2 else check
                    status=(index-3)//2
                    change=DECIDE[(j*5)%len(DECIDE)][status].format(r=ROLES[fix],x=target)
                    intro=[opener,change,pause]
                    changed=target
                expected=target if index==3 else facts[field]
                table[task].append(dict(turns=intro+[talk[field]],pair=j,side=side,role=field,task=index,
                    altered=status,expected=expected,opposite=flip,original=facts[field],new=changed))
    for k,rows in table.items():
        for j,s in enumerate(rows):
            v=rows[j^1]
            assert s["pair"]==v["pair"] and s["side"]!=v["side"]
            assert s["turns"][1:]==v["turns"][1:]
            if k in ROLES:
                assert (s["opposite"]==v["expected"]) if s["opposite"] else (s["expected"]==v["expected"])
            assert sum(w==s["expected"] for l in s["turns"][:-1] for w in re.findall("[A-Za-z]+",l))==1
    assert sum(bool(r["opposite"]) for rows in table.values() for r in rows)==24
    assert all(len(set(r["expected"] for r in v))>8 for v in table.values())
    return table,seen


def sign(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def locked(tests,lessons):
    cases,new=make()
    prior={s for row in lessons for s in row["turns"]}
    earlier={s for r in tests.values() for case in r for s in case["turns"]}
    hidden={s for v in cases.values() for row in v for s in row["turns"]}
    words={w.lower() for l in prior|earlier for w in re.findall("[A-Za-z]+",l)}
    assert not (hidden&(prior|earlier)) and not (new&words)
    return cases,dict(code=sign(cases),words=sign(sorted(new)),terms=len(new),utterances=len(hidden),
                pairs=SIZE//2,asks=SIZE*len(cases),seed=SEED)


if __name__=="__main__":
    a,b=make()
    print(sign(a),len(b))
