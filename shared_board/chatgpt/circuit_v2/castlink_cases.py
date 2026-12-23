"""CASTLINK. Earlier stories' first requests only. Never supply class numbers."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from headword_cases import course,examples,panel,book
from wicker_cases import pulse,WIDTH

MODES=("both","past","pool","gru")
PANELS=("lesson","common","reverse","adjective","wider","opening","far")
NEED=("common","far","reverse","adjective","wider")
STEPS=2048
RATE=.003
SALT=7271161


def stamp(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=True,separators=(",",":"),sort_keys=True).encode("ascii")).hexdigest()


def cut(message):
    # Punctuation informs a new sentence only. Apostrophes and digits are delimiters.
    a=[]
    first=True
    for w in re.findall(r"[a-z]+|[.?!]",message.lower()):
        if w in (".","?","!"):
            first=True
        else:
            a.append((w,int(first)))
            first=False
    assert a
    return a


@lru_cache(maxsize=10000)
def trace(w):
    return pulse(w)


def signals(text):
    chunks=[cut(x)for x in text]
    length=np.array([len(s)for s in chunks],dtype=np.int64)
    ink=np.zeros((len(text),int(length.max()),WIDTH+1),np.float32)
    for j,words in enumerate(chunks):
        for t,(w,new)in enumerate(words):
            ink[j,t,:WIDTH]=trace(w)
            ink[j,t,WIDTH]=new
    return ink,length


def practice(i):
    assert i in (1,2,3)
    lessons=[]
    for batch in course.generate(i):
        j=batch[0][1][0]
        assert j<10
        group=[]
        for d,(turns,marks)in enumerate(batch[:4]):
            assert marks[:2]==(j,d)
            text,_,(name,tool,place,kind)=turns[0]
            assert (place,kind)==(j,2) and name not in book.fixed(j)
            group.append((text,name,tool))
        assert len(set(s for s,a,b in group))==4
        lessons.extend(group)
    assert len(lessons)==4096
    assert all({r[k]for r in lessons}==set(range(12))for k in (1,2))
    return lessons


def decks(i):
    anchors=examples(i)
    result={s:[]for s in PANELS}
    for j,loc in enumerate(book.SCENES):
        people=book.fixed(j)
        a,b=(book.NAMES[v]for v in people)
        if j<10:
            # Bit one changes both people. All other wording from practice.
            for text,item in panel(anchors,j)[4:8]:
                assert item["bits"]==1
                result["lesson"].append((text,item["person"],item["device"]))
        for d in range(4):
            state,original=book.scenario("common",j,d)
            _,distant=book.scenario("far",j,d)
            x,y=[loc.issues[k].item for k in (d&1,1-(d&1))]
            before=f"At {loc.place}, "
            desc=loc.issues[d//2].problem[2]
            request=book.REQUESTS[0]
            phrase=f"{a} carries the {x} and {b} carries the {y}."
            assert original==f"{before}{phrase} {desc} {request}"
            reverse=f"the {x} is with {a} and the {y} is with {b}."
            variants=dict(common=original,reverse=original.replace(phrase,reverse),
                 adjective=original.replace("carries the ","carries the old "),
                 wider=original.replace("carries the ","carries a very old "),
                 opening=f"{desc} {before}{phrase} {request}",far=distant)
            for k,msg in variants.items():
                result[k].append((msg,state["name"],state["index"]))
    assert len({x for z in result.values()for x,*_ in z})==sum(map(len,result.values()))
    for k,z in result.items():
        assert len(z)==(40 if k=="lesson"else 48)
        for m,(_,a,b)in enumerate(z):
            assert a==z[m^3][1]!=z[m^1][1] and b==z[m^1][2]!=z[m^2][2]
    return result


def labels(i):
    return {k:[(p,t)for _,p,t in z]for k,z in decks(i).items()}
