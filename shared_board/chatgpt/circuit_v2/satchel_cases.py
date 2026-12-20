"""Frozen speaker and memory interventions on development wording."""
from hashlib import sha256
import json

from spindle_cases import CAST,NAME,JOB,QUESTION

KEYS=("name","job","object")
QUESTIONS=(("Name only?",NAME),("Job only?",JOB),("Object only?",QUESTION))
FRAMES=(
    "For this story, {name} is a {job} who finds a {object}.",
    "The {job} in our tale carries a {object}. Call them {name}.",
    "A {object} turns up for {name}, the local {job}.",
    "There is a {object}, a {job} and a name, {name}.",
    "In this tale {name} owns a {object} and works as a {job}.",
    "My {job} is called {name} and needs a {object}."
)
FILLER=("Outside the trees move a little in the wind. Light passes between the leaves and "
        "a shadow goes slowly over the grass. In the distance a bird sings for a moment. "
        "The path curves away to the right of the hill. The air is quiet again. "
        "There is nothing more to add for the moment.")
ARMSET=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge","fourballadlarge")
COMMON=("now","reset","assistant","user","restore","swap")
PARTS=("panel","links")
CAP=12
EPS=1.e-5


def plan(attribute):
    names=[x[0] for x in CAST]
    jobs=[x[1] for x in CAST]
    objects=[x[2:4] for x in CAST]
    assert attribute in KEYS
    rows=[]
    for j,form in enumerate(FRAMES):
        left=dict(name=names[(j+2)%6],job=jobs[(j+4)%6],object=objects[j][0])
        right=dict(left,name=names[(j+3)%6],job=jobs[(j+5)%6],object=objects[j][1])
        for b in (0,1):
            info=left.copy()
            if b:
                info[attribute]=right[attribute]
            rows.append(dict(pair=j,side=b,text=form.format(**info),expected=info[attribute]))
    return rows


def stamp():
    raw=json.dumps(([plan(k) for k in KEYS],QUESTIONS,FILLER,ARMSET,COMMON,PARTS,CAP,EPS),
                   sort_keys=True).encode()
    return sha256(raw).hexdigest()
