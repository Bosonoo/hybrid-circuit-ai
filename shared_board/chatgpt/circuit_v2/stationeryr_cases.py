"""One change to STATIONERY. Alternate which tool is mentioned first."""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_cases import (lesson as media,probes,held,signature,
                              lock as old,messages)
from motiver_cases import decks,old as early,revised

# Twelve forms x four combinations. Noun order controls the answer within
# each pair. Overall each noun occurs equally often on the correct side.
LEARN=(
 "I want {0}, not {1}.",
 "Not {1}. I want {0}.",
 "Choose {0} rather than {1}.",
 "Rather than {1}, choose {0}.",
 "Use {0} and avoid {1}.",
 "Avoid {1} and use {0}.",
 "Give me {0}, not {1}.",
 "I said no to {1}. Give me {0}.",
 "Please pick {0}. Leave {1} alone.",
 "Leave {1} alone. Please pick {0}.",
 "My answer should involve {0}. Don't use {1}.",
 "Don't use {1}. My answer should involve {0}.")
TERMS=(("the pen","the keyboard"),("ink","typing"),("handwriting","the keys"),("the pen","the keys"))
SEEN=(
 "Try {0}, not {1}.",
 "Not {1}. Try {0}.",
 "I would choose {0} rather than {1}.",
 "Rather than {1}, I'd like {0}.",
 "Use {0} but avoid {1}.",
 "Avoid {1}. Go with {0}.",
 "What I wanted was {0}, not {1}.",
 "I said no to {1}. Can we use {0}?",
 "Please take {0}. Leave {1} aside.",
 "Leave {1} aside. Please take {0}.",
 "My vote is for {0}. Don't use {1}.",
 "Don't use {1}. My vote is for {0}.")
TERMS2=(("ink","the keyboard"),("handwriting","typing"),("the pen","typing"),("ink","the keys"))
HALT=("No answer yet.","Do nothing just yet.","Leave me a moment to decide.",
 "I haven't chosen a tool yet.","No answer for the moment.","Hold off on both.",
 "Wait before you do anything.","Keep both tools still.","No writing for now.",
 "Don't do that just yet.","Let's wait before replying.","Stand by for a decision.")
ADDS=("","Please. ","For the word. ","As for that. ")


def words(text):
    return Counter(re.findall("[a-z']+",text.lower()))


def pair(form,terms):
    a,b=terms
    return form.format(a,b),form.format(b,a)


def lesson(i):
    for d in media(i):
        # First 8 x 6 lead-ins cover the 48 groups. Preserve other commands.
        if d["group"]%4==1 and d["group"]//4%16<8 and d["intent"]<2:
            j=d["group"]//4
            k=j//16*8+j%16
            p=pair(LEARN[k%12],TERMS[k//12])
            d=dict(d,prompt=p[d["intent"]])
        yield d


def exam():
    for j in range(48):
        k=(17*j+5)%48
        f,n=k%12,k//12
        texts=(*pair(SEEN[f],TERMS2[n]),ADDS[n]+HALT[f])
        for i,s in enumerate(texts):
            yield dict(group=j,scene=26541+j,intent=i,prompt=s,first=1-f%2)


def audit():
    rows=list(exam())
    earlier=messages(probes()+decks()["opposed"]+[d for q in held().values() for d in q])
    for i in (1,2,3):
        for fn in (early,revised.practice):
            for q in fn(i):
                earlier.update(messages(q))
    assert len(rows)==len(messages(rows))==144 and not earlier&messages(rows)
    for j in range(0,144,3):
        a,b,c=rows[j:j+3]
        assert a["scene"]==b["scene"]==c["scene"]
        assert a["prompt"]!=b["prompt"] and words(a["prompt"])==words(b["prompt"])
    assert Counter(d["first"] for d in rows[::3])=={0:24,1:24}
    assert not set(LEARN)&set(SEEN) and not set(TERMS)&set(TERMS2)
    summary=[]
    for i in (1,2,3):
        a=list(media(i))
        b=list(lesson(i))
        assert len(a)==len(b)==1536
        diffs=[j for j,(x,y) in enumerate(zip(a,b)) if x!=y]
        assert len(diffs)==96 and len(messages([b[j] for j in diffs]))==96
        assert all(x==dict(y,prompt=x["prompt"]) for x,y in zip(a,b))
        for j,k in zip(diffs[::2],diffs[1::2]):
            assert j+1==k and b[j]["intent"]==0 and b[k]["intent"]==1
            assert words(b[j]["prompt"])==words(b[k]["prompt"])
        assert not messages([b[j] for j in diffs])&earlier
        assert not messages(a+b)&messages(rows)
        assert all(len(d["prompt"])<=72 and d["prompt"].isascii() for d in b+rows)
        summary.append(dict(seed=i,keep=signature(a),new=signature(b),count=len(messages(b)),
            characters=sum(len(d["prompt"]) for d in b)))
    return dict(prior=old(),exam=signature(rows),lessons=summary)


def lock():
    return signature(audit())


if __name__=="__main__":
    print(lock(),audit()["lessons"][0])
