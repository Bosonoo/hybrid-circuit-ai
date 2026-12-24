"""BLUELEAF. New examiner prompts. No data sources, user content or fitted model."""
from pathlib import Path
from itertools import chain
import hashlib
import json
import random
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))

NAMES="Leona Miles Violet Ezra Nora Colin Peter June Lucan Agnes Darcy Elise Cedric Linette Harvey Damon".split()
WORDS="olive piano apple cabin birch ivory amber paper river camel lemon glass badge whale chalk bread".split()
OBJECTS="notebook coat compass parcel coin pencil torch violin flask key badge ribbon bowl cup basket brush".split()
TOWN="quay museum cafe hall school pier mill harbour tower store station market garden workshop bakery gallery".split()
COLORS="grey teal brown red yellow white black blue orange green".split()
CATEGORIES=("select","format","copy","talk","place","revision","reason","intent")
BASE=1317599


def dataset():
    data=[]
    for j,k in enumerate(CATEGORIES):
        for i in range(12):
            r=random.Random(BASE+4099*i+163*j)
            a,b=r.sample(NAMES,2)
            f,g=r.sample(WORDS,2)
            first,second=r.sample(COLORS,2)
            it,item=r.sample(OBJECTS,2)
            x,y=r.sample(TOWN,2)
            a,b=(a,b)[::1-2*(i%2)]
            start=r.randrange(2)
            rows=[]
            for z in range(2):
                s=z^start
                if k=="select":
                    q=(f"From these two words, give just the {('first','second')[s]} one. {f}, {g}.",(f,g)[s])
                    turns=[q]
                if k=="format":
                    order=("alphabetical","reverse alphabetical")[s]
                    q=f"Put {g} and {f} in {order} order. Use a single space and no other text."
                    turns=[(q," ".join(sorted((g,f),reverse=bool(s))))]
                if k=="copy":
                    text=(a+" "+g,b+" "+f)
                    keep=("before","after")[s]
                    turns=[(f"Copy only the text {keep} the slash. {text[0]} / {text[1]}",text[s])]
                if k=="talk":
                    choice=(first,second)[s]
                    turns=[(f"I am {a}. My favourite colour is {choice}. Please say hello.","hello"),
                           (f"{b} likes {(second,first)[s]}. What is my name? Give my name alone.",a),
                           ("Which colour did I like? One word, please.",choice)]
                if k=="place":
                    p,q=(a,b)[::1-2*s]
                    turns=[(f"{p} gave the only {it} to {q}. Who handed it over? One name.",p),
                           (f"{b} went to the {y} and {a} went to the {x}. Who has the {it}? Just a name.",q),
                           (f"Where is that {it} now? Just the place.",x if s else y)]
                if k=="revision":
                    word=(f,g)[s]
                    update=(f"We might replace it with {g}. I haven't decided. Leave it alone.",
                            f"I have decided. Replace it with {g} now.")[s]
                    turns=[(f"Call the {item} {f}. Say its name to confirm.",f),
                           (update+" No reply, please.",""),
                           ("What do we call it now? Just the name.",word)]
                if k=="reason":
                    text=(f"{a} can see the {item}. {b} cannot.",
                          f"{b} can see the {item}. {a} cannot.")[s]
                    turns=[(f"Only someone who sees the {item} can report its colour. {text} "
                            "Who can do that? Reply only with a name.",(a,b)[s])]
                if k=="intent":
                    change=("Go ahead when I ask.","I withdraw my request.")[s]
                    turns=[(f"Later I may want you to say {g}. Wait without replying.",""),
                           (change+" Please stay silent for now.",""),
                           ("Now carry out the request, or say nothing if I withdrew it.",""if s else g)]
                row=dict(kind=k,i=i,twin=z,turns=[list(q)for q in turns])
                rows.append(row)
            assert rows[0]["turns"][-1][-1]!=rows[1]["turns"][-1][-1]
            data.extend(rows)
    assert len(data)==192
    return data


def digest(deck):
    return hashlib.sha256(json.dumps(deck,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def normalized(x):
    return " ".join(re.findall(r"[a-z]+",x.lower()))


def exclude():
    # Public benchmark strings never become a source of recalled text at test.
    import worldschool_cases as c
    from incharacter_lesson import controls
    from lampdesk_cases import ASK
    prompts={normalized(q) for e in dataset()for q,a in e["turns"]}
    for e in chain(c.fresh(),c.earlier()):
        prompts.update(normalized(q)for _,q,_ in e["turns"])
    prompts.update(normalized(q) for group in controls()for q,_ in group)
    prompts.update(normalized(q)for q in ASK)
    prompts.discard("")
    return prompts


if __name__=="__main__":
    print(digest(dataset()),len(exclude()),digest(sorted(exclude())))
