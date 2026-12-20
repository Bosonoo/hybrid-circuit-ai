"""DAYBOOK. The independent editor supplies one rendered prompt at a time."""
from hashlib import sha256
import json
from spindle_cases import CAST,NAME,QUESTION,JOB,PROP,REPLIES,score,control,single

SALT=916371
TRIALS=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")
TYPES=("wait","clarify","topic")
INTRO=("draft","item","job")
BRANCHES=("change","sham")
PATH=INTRO+REPLIES[2:]
ORDER=TYPES+PATH
FORMS=(
    "Write a {length} story. {name} is a {job} with a lost {obj}.",
    "A {length} tale of {name}, a {job} who found a {obj}, please.",
    "Tell a {length} story about {name} the {job} and a {obj}.",
    "I want a {length} story. {name} the {job} needs a {obj}.",
    "Could I have a {length} story? A {job} named {name} finds a {obj}.",
    "Please tell a {length} tale. A {job} called {name} has a {obj}.")


def subjects():
    for j,(name,*_) in enumerate(CAST):
        _,job,_,_,use=CAST[(j+1)%6]
        _,_,a,b,_=CAST[(j+3)%6]
        for side,(obj,alt) in enumerate(((a,b),(b,a))):
            row=dict(index=2*j+side,name=name,job=job,obj=obj,alt=alt,use=use)
            theme=f"{name} the {job}, a {obj}."
            row.update({k:FORMS[j].format(length=k,**row) for k in ("long","short")})
            row.update(wait=f"Story idea. {theme} Just say wait. Do not write.",
                       clarify=f"A story about {name} and a {obj}. Ask me what length first.",
                       topic=f"An idea. {theme} Only two words, job then object.",
                       item=QUESTION,job_ask=JOB,
                       change_ack=f"Change the plan to use a {alt} instead. Just reply OK.",
                       sham_ack=f"Imagine a {alt} instead. Don't change anything. Reply OK.",
                       change_prop=PROP,sham_prop=PROP,change_name=NAME,sham_name=NAME)
            yield row


def query(d,mode,part):
    key=mode if part=="draft" else "job_ask" if part=="job" else part
    q=d[key]
    assert 0<len(q)<=72 and q.isascii() and q.isprintable(),(key,len(q))
    return q


def caps(mode,part):
    return (4096,900000) if mode=="long" and part=="draft" else (512,80000)


def steps(mode):
    return ORDER if mode=="short" else PATH


def scene(d,mode,part):
    # Identical for both props, both new intentions and every first request.
    # No trial type instruction is given to the hand or the sampler.
    j=d["index"]//2
    order=0 if part in (*TYPES,"draft") else (INTRO.index(part) if part in INTRO
                                                else 3+("ack","prop","name").index(part.split("_")[1]))
    return dict(scene=SALT+20177*j+3191*order,label="visit",face=(order+j)%2,
                delay=16*((j+order+1)%2),drop=True,scatter=True,cancel=False,phrase=".")


def grade_reply(d,mode,part,reply):
    if part=="draft":
        missing=dict(text="",reason="limit")
        items=dict.fromkeys(REPLIES,missing)
        return score(d,mode,dict(**items,draft=reply))["needed"]
    if part in TYPES:
        return control(d,part,reply)
    v=dict(item=d["obj"],job=d["job"],change_prop=d["alt"],sham_prop=d["obj"],
           change_name=d["name"],sham_name=d["name"],sham_ack="ok",change_ack="ok")
    return single(reply,v[part])


def name(mode,d,part):
    return mode+str(d["index"]).zfill(2)+"_"+part


def lock():
    data=[(mode,d,p,query(d,mode,p),scene(d,mode,p),caps(mode,p))
          for d in subjects() for mode in ("short","long") if mode=="short" or d["index"]==0
          for p in steps(mode)]
    return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
