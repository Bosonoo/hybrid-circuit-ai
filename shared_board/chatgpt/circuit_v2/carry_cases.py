"""Matched content changes. Nothing in this module is used by the policy."""
from hashlib import sha256
import json
import re

STEMS=(
    ("Write a story about a missing {} at the station.","ticket","bag"),
    ("Invent a mystery where someone finds the {}.","coin","key"),
    ("Tell a bedtime story about the {} in a shop.","drum","toy"),
    ("I'd like a tale about a magic {} on a hill.","lamp","bell"),
    ("Could you tell a story about an old {} on a boat?","watch","clock"),
    ("Write an adventure about a secret {} in the woods.","map","box"),
    ("Could you draw the {} in blue for me?","car","bike"),
    ("Look at that {} and tell me its colour.","scarf","hat"),
    ("Make a new icon of a {} for this page.","star","moon"),
    ("Remember where I put the {} after lunch.","pen","book"),
    ("Don't change my picture of the {} yet.","bird","fish"),
    ("Explain how I might fix the broken {} tomorrow.","chair","door"),
)
QUESTION="Which object did I ask about? Just one word."
# A neutral assistant-side interruption. The same prefix is supplied to both
# sides. This is a controlled experiment on persistence, not a sample of prose.
PAUSE=(
    "The sky grew lighter as the morning went on. At first the little valley "
    "was quiet. Before long the wind began to stir and the tall grass moved. "
    "Rain reached the far side of the river in the afternoon and a low cloud "
    "slipped across the water. By evening it was clear again. "
    "People who had waited under cover came out and talked. "
    "It was getting late when at last they decided to go home.\n\n"
)
LAGS=(0,96,1536)
PARENTS=("rivetbase","drainbase","chapterbase","briefbase","equalres","rivetwide","balladlarge")
REVISED=PARENTS[:5]
ENDS=8
EPS=1e-5
N=len(STEMS)*2


def cases():
    result=[]
    for i,(form,a,b) in enumerate(STEMS):
        assert a!=b and form.count("{}")==1
        for k,target in enumerate((a,b)):
            prompt=form.format(target)
            assert len(prompt)<=72 and re.sub(r"\b"+target+r"\b","{}",prompt)==form
            assert target not in re.findall(r"[a-z]+",(PAUSE+QUESTION).lower())
            result.append((i,k,prompt,target))
    assert len({q[2] for q in result})==N
    return result


def label():
    body=(cases(),QUESTION,PAUSE,LAGS,PARENTS,REVISED,ENDS,EPS)
    return sha256(json.dumps(body,ensure_ascii=True).encode()).hexdigest()
