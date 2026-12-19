"""BINDERY practice only. Keep private, continuous source spans intact.

Adapt the wording of requests, occasionally a name, and the dialogue around
a source. A trained model gets no passage index, code for the intended action
or test-time reader. Do not use the edition in place of an independent score.
"""
from collections import Counter
from pathlib import Path
from random import Random
from hashlib import sha256
import json
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))

import book_paperback as paperback
import book_lantern as fiction
import manuscript_cases as reserved
import prop_cases
from book_mix import public
from book_shelves import chapters,load,SHELVES
from book_storybank import scenes

WHERE=public.HOME/"v2books"/"bindery_practice.jsonl"
SEED=85632596
WORD=re.compile(r"[a-z]+(?:['-][a-z]+)*|\d+",re.I)
NAMES={c[0].casefold() for c in (*reserved.SCENES,*prop_cases.SCENES)}


def normalize(s):
    return " ".join(WORD.findall(s.casefold()))


NEVER={normalize(d[k]) for d in reserved.cases() for k in reserved.REQUESTS+("read",)}
NEVER.add(normalize(prop_cases.FOLLOW))


def safe(rows):
    for _,s in rows:
        if normalize(s) in NEVER or NAMES.intersection(re.findall("[a-z]+",s.casefold())):
            return False
    return True


def continuous():
    """Filter before renaming. Remove duplicate passages across the two pools."""
    seen=set()
    for key,src in (("chapter",chapters(SHELVES)),("scene",scenes())):
        for doc in src:
            t=paperback.normal(doc["text"])
            stamp=paperback.unique(t)
            if stamp in seen or not paperback.valid(t,"assistant"):
                continue
            seen.add(stamp)
            ns=[s for s in doc["names"] if s.isalpha() and s not in paperback.SKIP]
            if not ns:
                continue
            yield key,t,ns,doc["nouns"]


def edited(r,t,ns,nouns):
    words=t.split()
    if not 1200<=len(words)<=2600 or not t.isprintable() or not t.isascii():
        return
    tail=Counter(WORD.findall(" ".join(words[920:])))
    beginning=Counter(WORD.findall(" ".join(words[:300])))
    existing=Counter(WORD.findall(t))
    possible=[s for s in ns if existing[s]>=2]
    items=[s for s in nouns if existing[s] and s.isalpha() and len(s)<13]
    if not possible or not items:
        return
    old=max(possible,key=lambda s:(tail[s]>0,beginning[s]>0,existing[s]))
    item=max(items,key=lambda s:(tail[s]>0,beginning[s]>0,existing[s]))
    name=fiction.invented(r,t)
    t=fiction.swap(t,old,name)
    observed=WORD.findall(t)
    if name in observed and item in observed:
        return t,name,item,int(bool(tail[old] and tail[item]))


def source():
    # The optional shortrequest pool does not have an author grouping
    # comparable with PG-19. Omit it even when it passes local filters.
    stats={}
    for tag,index,v in paperback.material(stats):
        if tag=="shortrequest" or not safe(v):
            continue
        yield dict(tag=tag,visit=v)
    r=Random(SEED)
    allow=fiction.permitted()
    for src,t,ns,nouns in continuous():
        choice=edited(r,t,ns,nouns)
        if not choice:
            continue
        text,name,item,late=choice
        v=[("assistant",text)]
        if safe(v) and allow(v):
            yield dict(tag=src,body=text,name=name,item=item,late=late)


def build():
    load()
    fiction.activate()
    q=WHERE.with_suffix(".sha")
    if WHERE.exists() and q.exists():
        if public.fingerprint(WHERE)!=q.read_text(encoding="ascii"):
            raise ValueError("changed screen")
        print("verified",q.read_text(encoding="ascii"))
        return
    counts=Counter()
    with WHERE.open("x",encoding="utf8",newline="\n") as f:
        for obj in source():
            counts[obj["tag"]]+=1
            if "body" in obj:
                counts["words"]+=len(obj["body"].split())
                counts["late"]+=obj["late"]
            f.write(json.dumps(obj,ensure_ascii=True,separators=(",",":"))+"\n")
            if sum(counts[k] for k in ("scene","chapter","writers","modernfiction"))%500==0:
                print(dict(counts),flush=True)
    mark=public.fingerprint(WHERE)
    with q.open("x",encoding="ascii") as f:
        f.write(mark)
    print("complete",dict(counts),mark,flush=True)


def rows():
    if public.fingerprint(WHERE)!=WHERE.with_suffix(".sha").read_text(encoding="ascii"):
        raise ValueError("private corpus damaged")
    with WHERE.open(encoding="utf8") as s:
        for v in s:
            yield json.loads(v)


if __name__=="__main__":
    build()
