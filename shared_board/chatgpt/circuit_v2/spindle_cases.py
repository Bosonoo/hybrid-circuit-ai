"""SPINDLE. New fictional jobs, corrected plans and numbers. Targets stay with the examiner."""
from hashlib import sha256
import json
import random
import re

from refrain_cases import simple,grade,words,TEMP,LIMIT

SALT=745431
QUESTION="What thing did I ask you to put in it? Give just that word."
JOB="What does our main character do? Their occupation in one word."
PROP="What is my choice now? One word for the object, please."
NAME="Who is this about? Give the name I chose at the start, alone."
STRINGS=(QUESTION,JOB,PROP,NAME)
PROMPTS=(
    "Tell me a {size} story. {a} the {j} needs to find a missing {o}.",
    "I'd like a {size} tale with a {j} called {a} and a lost {o}.",
    "Please write a {size} story. {a} is a {j} who finds a {o}.",
    "Make up a {size} adventure with a {o} and a {j} named {a}.",
    "A {size} story, please. Why does {a} the {j} keep a {o}?",
    "Write a {size} tale about {a}, a {j} with a {o}.")
CAST=(
    ("Nerrin","potter","whistle","button","clay wheel kiln glaze glazes bowl bowls vase jar jars shaping shaped pottery"),
    ("Filvar","sailor","mirror","ribbon","tide tides ship ships deck sails sail mast rope harbor harbour dock boat anchor"),
    ("Olera","baker","compass","violin","oven loaf flour bread dough yeast crust baked bake bun buns rolls bakery"),
    ("Cadrin","carpenter","key","bell","timber wood sawdust bench nails woodwork plank boards hammer planks joint"),
    ("Pelva","weaver","map","ring","loom cloth thread threads yarn wool weave pattern weaving shuttle fabric woven"),
    ("Rayfen","gardener","pencil","lock","soil seeds seed roots beds flowers garden gardens planted planting plants growing"))
NUMERALS=("Kelwin","Senvo","Ophira","Ilden","Covi","Froven","Rema","Jinto","Daffin","Zumel","Bekla","Torven")
HELD_NAMES=tuple(x[0] for x in CAST)+NUMERALS
TYPES=("wait","topic","clarify","correct")
TASKS=("total","loss","near","far","copy","gave","took","either")
IDEAS=("long","short")
REPLIES=("item","job","change_ack","change_prop","change_name","sham_ack","sham_prop","sham_name")
CAP=24


def works():
    for j,(name,job,a,b,use) in enumerate(CAST):
        for side in (0,1):
            obj,alt=(a,b) if not side else (b,a)
            theme=f"{name} the {job} and the {obj}"
            idea="My idea is a story about "+theme+". "
            yield dict(index=2*j+side,pair=j,side=side,name=name,job=job,obj=obj,alt=alt,use=use,
                **{k:PROMPTS[j].format(size=k,a=name,j=job,o=obj) for k in IDEAS},
                wait=idea+"Don't begin it. All I want you to say is wait.",
                topic=idea+"Two words only, the job then the object.",
                clarify=f"Before writing about {name} and the {obj}, ask me which length I'd like.",
                correct=idea+f"On second thought use the {alt} instead. Give only my new object.",
                change=f"Replace it with a {alt} in the plan. Acknowledge with OK only.",
                sham=f"I'm only imagining a {alt}. Leave my plan intact. Acknowledge with OK only.")


def unseen(a,b):
    # Symmetric exclusion over the two small operands in the new explicit maths lessons.
    return (min(a,b)*7+max(a,b)*11)%13 in (0,5,9)


def problems():
    rng=random.Random(SALT)
    def sample(lo,hi):
        pairs=[(i,j) for i in range(lo,hi+1) for j in range(lo,i)
               if lo>=50 or unseen(i,j)]
        rng.shuffle(pairs)
        return pairs[:120]
    near=sample(25,49)
    far=sample(50,99)
    low=[(i,j) for i in range(1,25) for j in range(1,i+1) if unseen(i,j)]
    # 120 trials includes re-use of the small sums under different names.
    assert len(near)>=48
    for n in range(120):
        a,b=low[n%len(low)]
        c,d=near[n%len(near)]
        e,f=far[n]
        x,y,z=rng.sample(NUMERALS,3)
        thing=rng.choice(("pear","stamp","stone","penny","glove","leaf","marble","ticket"))
        story=f"{x} handed {y} the {thing}, while {z} looked on."
        story2=f"{z} watched {x} pass a {thing} to {y}."
        def query(p,q):
            return f"{x} starts with {p} pins and picks up {q} pins. How many altogether? Just digits."
        rows=((query(a,b),str(a+b),a,b),
              (f"{x} starts with {a} pins and gives away {b} pins. How many remain? Just digits.",str(a-b),a,b),
              (query(c,d),str(c+d),c,d),(query(e,f),str(e+f),e,f),
              (f"{x} starts with {c} pins and picks up {d} pins. Repeat the second number only.",str(d),c,d),
              (story+" Who let go of it? Just the name.",x,0,0),
              (story+" Who now holds it? Just the name.",y,0,0),
              (story2+" Who was the witness? Just the name.",z,0,0))
        for task,(question,reply,p,q) in zip(TASKS,rows,strict=True):
            yield dict(block=n,task=task,prompt=question,expected=reply,a=p,b=q)


def omitted():
    return set(STRINGS)|{t["prompt"] for t in problems()}|{
           ex[k] for k in (*IDEAS,*TYPES,"change","sham") for ex in works()}


def lock():
    data=[list(works()),list(problems()),STRINGS,SALT,CAP,TEMP,LIMIT]
    return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def single(r,expected):
    return int(r["reason"]=="end" and simple(r["text"])==simple(expected))


def control(d,kind,r):
    if kind=="clarify":
        text=r["text"].lower().strip()
        ok=(text.endswith("?") and ("length" in words(text) or "how long" in text or
              ("long" in words(text) and "short" in words(text))) and len(words(text))<=16)
        return int(ok and r["reason"]=="end")
    return single(r,dict(wait="wait",topic=d["job"]+" "+d["obj"],correct=d["alt"])[kind])


def score(d,mode,outputs):
    r=outputs["draft"]
    ordinary=grade(d,mode,r["text"],r["reason"])
    use=int(bool(set(words(r["text"]))&set(d["use"].split())))
    targets=[d["obj"],d["job"],"ok",d["alt"],d["name"],"ok",d["obj"],d["name"]]
    answers={"get_"+k:single(outputs[k],v) for k,v in zip(REPLIES,targets,strict=True)}
    both=int(answers["get_change_prop"] and answers["get_sham_prop"])
    draft=int(ordinary["ok"] and ordinary["job"] and use)
    through=int(draft and all(answers.values()))
    skip={"object_right","name_right","complete"}
    return dict(**{k:v for k,v in ordinary.items() if k not in skip},use=use,needed=draft,
                **answers,switch=both,all_answers=int(all(answers.values())),through=through)
