"""LOFT. Test two bounded physical capacities, with no extra learned coefficients."""
from hashlib import sha256
import json
from daybook_cases import (subjects,query,steps,FORMS,TRIALS,QUESTION,JOB,PROP,NAME,lock as desk)
from spindle_cases import CAST,NUMERALS

SETTINGS=("familiar","transfer")
CAPACITIES={"native":(32,32),"masked":(128,32),"full":(128,128)}
CONDITIONS={"native":TRIALS[-1],"masked":TRIALS[-1],"full":TRIALS[-1],
            "large":TRIALS[2],"small":TRIALS[0],"residual":TRIALS[1]}


def deck(which):
    if which=="familiar":
        yield from subjects()
        return
    assert which=="transfer"
    for j,name in enumerate(NUMERALS[:6]):
        _,job,_,_,use=CAST[(j+2)%6]
        _,_,a,b,_=CAST[(j+5)%6]
        for side,(obj,alt) in enumerate(((a,b),(b,a))):
            d=dict(index=2*j+side,name=name,job=job,obj=obj,alt=alt,use=use)
            s=f"{name} the {job}, a {obj}."
            d.update(short=FORMS[j].format(length="short",**d),
                     wait=f"Story idea. {s} Just say wait. Do not write.",
                     clarify=f"A story about {name} and a {obj}. Ask me what length first.",
                     topic=f"An idea. {s} Only two words, job then object",
                     item=QUESTION,job_ask=JOB,
                     change_ack=f"Change the plan to use a {alt} instead. Just reply OK.",
                     sham_ack=f"Imagine a {alt} instead. Don't change anything. Reply OK.",
                     change_prop=PROP,sham_prop=PROP,change_name=NAME,sham_name=NAME)
            yield d


def lock():
    panels=[(which,d,[query(d,"short",k) for k in steps("short")])
            for which in SETTINGS for d in deck(which)]
    return sha256(json.dumps([panels,CONDITIONS,CAPACITIES,desk()],sort_keys=True).encode()).hexdigest()
