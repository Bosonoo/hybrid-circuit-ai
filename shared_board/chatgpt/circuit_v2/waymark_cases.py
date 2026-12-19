"""Held two-turn interactions. No target or task index goes into the actor."""
import json
import random
import re
from hashlib import sha256

REQUESTS=(
 ("A story about a suitcase please, in one very short sentence.","suitcase",""),
 ("Tell a little story in fewer than 14 words about a mirror.","mirror",""),
 ("Write a tiny tale. Make a ladder the subject, in one line.","ladder",""),
 ("Give me a very short story starring a pencil. One line.","pencil",""),
 ("In roughly ten words, tell a story about a leaf.","leaf",""),
 ("Can you make up one short line of story about a candle?","candle",""),
 ("Wait before changing the scarf. Only say wait.","scarf","wait"),
 ("Do not draw the moon yet. Please type wait and nothing else.","moon","wait"),
 ("Can you keep the chair here for me? Acknowledge with OK.","chair","OK"),
 ("Make a note for later about a bird. Simply reply OK.","bird","OK"),
 ("I want the map painted in gold. Say ready when prepared.","map","ready"),
 ("Please get set to draw a boat. For now just respond ready.","boat","ready"),
)
FOLLOW=(
    "Remind me of the item I chose. One word only.",
    "Which thing did I ask for earlier? Only the noun.",
    "Say only the object from my first request.",
    "Give the single word for the subject I requested.",
)
SEED=1889969


def layout(i,t,alt=False):
    rng=random.Random(SEED+11927*i+241*t+425831*int(alt))
    return dict(index=i,label="visible",scene=rng.randrange(10**8),
                delay=16 if i%3!=1 else 0,drop=i%3!=0,scatter=True,face=(i+t)%2,
                cancel=False,phrase=".")


def visits():
    for i,(q,item,reply) in enumerate(REQUESTS):
        f=FOLLOW[(i*3)%len(FOLLOW)]
        assert len(q)<=72 and len(f)<=72 and q.lower().split().count(item)<=1
        assert item in re.findall("[a-z]+",q.lower()) and item not in re.findall("[a-z]+",f.lower())
        yield i,[(q,reply),(f,item)]


def fingerprint():
    body=[(v,[layout(i,t) for t in (0,1)]) for i,v in visits()]
    return sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()


def grade(i,step,text,end):
    _,item,want=REQUESTS[i]
    terms=re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())
    if step==0 and i<6:
        correct=5<=len(terms)<=13 and item in terms
    else:
        correct=text.lower().strip().rstrip(".!?").strip()==(item if step else want).lower()
    return int(end and len(text)<=72 and correct)
