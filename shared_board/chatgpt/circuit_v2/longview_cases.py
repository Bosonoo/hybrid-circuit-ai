"""Locked matched story requests. No language models or training array dependencies."""
from hashlib import sha256
import json
import re
from spindle_cases import TEMP,LIMIT,CAP,SALT,score,REPLIES
from refrain_cases import words

DECK=(
    ("Merilo","Kevara","baker","bell","kite","oven flour bread dough crust yeast loaf bake bakery"),
    ("Parvoni","Lezaro","painter","mirror","pencil","paint ink colours colors brush studio canvas painted"),
    ("Tomiren","Arevia","tailor","clock","ring","needle thread sewing seam coat stitch cloth cloths sew"),
    ("Solvena","Breylin","sailor","purse","map","sail ship boat wind tide mast anchor sea deck"),
    ("Zamorael","Quenira","teacher","lock","stamp","book school books classroom class lesson desk students"),
    ("Cavidor","Minavra","gardener","glove","whistle","soil seeds tools flowers tree garden plant seed water")
)
FRAMES=(
    "I'd like a long story, please. The lead is a {job} called {name}. A missing {obj} should matter to the ending.",
    "Take {name} the {job} on an adventure. Write me a long story that brings back the {obj} at the end.",
    "Can you write a long story for me about a {job} and a {obj}? The character's name is {name}.",
    "For my long story choose {name}, a {job} with a {obj}. Please use that same name all the way through.",
    "Here's a story request. {name}, a {job}, comes across a {obj}. I'd like the long version.",
    "Write a long tale where {name} is a {job}. Have the {obj} turn up again near the end."
)
QUESTIONS=("Which object did I ask about in that request? One word.",
           "What job did I give the character in the story? Just the occupation.",
           "Name the item I want now. Just one word.",
           "Who did I want the story to focus on? Just the name.")
MODES=("untouched","sham","erase","swap")
DECIDE=96
LEX=re.compile("[A-Za-z]+(?:'[A-Za-z]+)?")


def scenes():
    for p,(a,b,job,obj,alt,cues) in enumerate(DECK):
        for side,(name,twin) in enumerate(((a,b),(b,a))):
            yield dict(index=2*p+side,pair=p,side=side,name=name,twin=twin,job=job,obj=obj,alt=alt,
                  use=cues,long=FRAMES[p].format(job=job,obj=obj,name=name),
                  change="For the next version use the "+alt+" instead. Answer just OK.",
                  sham="What if we used the "+alt+"? Leave it as it is. Answer just OK.")


def marks():
    return set(QUESTIONS)|{z[k] for z in scenes() for k in ("long","change","sham")}


def identity():
    q=list(scenes())
    assert len(q)==len({r["name"] for r in q})==12
    for i in range(0,12,2):
        a,b=q[i:i+2]
        assert a["long"].replace(a["name"],b["name"])==b["long"]
        assert a["twin"]==b["name"] and b["twin"]==a["name"]
    return sha256(json.dumps([q,MODES,QUESTIONS,TEMP,LIMIT,CAP,SALT,DECIDE],sort_keys=True).encode()).hexdigest()


def flags(item,raw,stop):
    tokens=[w.lower().removesuffix("'s") for w in LEX.findall(raw)]
    assert len(tokens)==len(words(raw))
    name=item["name"].lower()
    other=item["twin"].lower()
    n=len(tokens)
    grams=list(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))
    varied=int(10*len(set(grams))>=9*max(1,len(grams)))
    fix=int(20*tokens.count(name)>n)
    who=int(name in tokens[900:])
    opposite=int(other in tokens[900:])
    early=int(name in tokens[:100])
    present=int(other in tokens)
    good=int(n>=1200 and stop=="end" and early and who and varied and not (fix or present))
    return dict(mark=good,first100=early,after900=who,mentions=tokens.count(name),other=present,
           other_late=opposite,donor_only=opposite*(1-who),kept_only=who*(1-opposite),
           object_late=int(item["obj"] in tokens[900:]),overuse=fix,varied=varied)


def assessment(probe,answers):
    result=[]
    for d,row in zip(scenes(),answers,strict=True):
        r=row["draft"]
        assert set(row)=={"draft",*REPLIES} and probe in MODES
        assert len(r["ids"])<=LIMIT and r["reason"] in ("end","limit")
        strong=score(d,"long",row)
        stats=flags(d,r["text"],r["reason"])
        result.append(dict(index=d["index"],pieces=len(r["ids"]),stopped_reply=int(r["reason"]=="end"),
            reached_swap=int(len(r["ids"])>=DECIDE),proof=sha256(r["text"].encode()).hexdigest(),
            blocked=sum(v["blocked"] for v in row.values()),**strong,**stats))
    return result
