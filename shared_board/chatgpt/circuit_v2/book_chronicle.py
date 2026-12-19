"""V2CHRONICLE training only. Three disjoint sources of full visits.

Materialize reviewed numerical shards. Do not send source loaders to a learner.
"""
import argparse
from itertools import chain
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_course import (interleave,chapters,records,clean,longform,chat,WEAK,suitable,sources,
                         ROOT,Tokenizer,make,signature,reserved,turns,KNOWN,fresh)
from book_grounded import reason
from book_practice import invent
from book_switch import exclusions
import book_witness as held

PARTS=("discussion","library","changes")


def forbidden():
    reject=exclusions()
    reserved_words=re.compile(r"\b(?:"+"|".join(held.names()+held.JOBS+held.CRAFT)+r")\b",re.I)
    queries={" ".join(s.lower().split()) for _,_,s,_,_ in held.cases()}
    def denied(v):
        return (reject(v) or any(reserved_words.search(t) or " ".join(t.lower().split()) in queries for _,t in v))
    return denied


def discussion(r):
    def general(source):
        for v in chat(source):
            if not clean(v) or any(len(t)>3800 or not suitable(t) or WEAK.search(t) for _,t in v):
                continue
            if sum(len(s) for _,s in v)<6200:
                yield v

    def read():
        # Full evidence in the user turn. A natural reply stays in the answer.
        for v in chat("chat1"):
            if not clean(v) or len(v)<4 or any(WEAK.search(t) or not suitable(t,1900) for _,t in v):
                continue
            if len(v[1][1].split())<16:
                continue
            q=r.choice(["A conversation so far.","Here is what two of us have said.","My notes."])
            q+=f"\nI asked, \"{v[0][1]}\"\nThe answer was, \"{v[1][1]}\"\n"
            yield turns(q+v[2][1],v[3][1])

    yield from interleave(r,{"conversation":(42,general("daily")),"requests":(20,general("requests")),
                            "read":(8,read()),"open":(30,chain.from_iterable(
                            general(f"chat{j}") for j in (0,2,3)))})


def library(r):
    from book_narrative import original
    def older():
        rows=list(chapters(("shelf0","shelf1","shelf2")))
        r.shuffle(rows)
        for v in rows:
            a=v["names"][0]
            item=r.choice(v["nouns"])
            text=v["text"]
            if len(v["names"])>1:
                b=v["names"][1]
                a=f"{a}, {b}"
            request=r.choice(["A long chapter, please.","Write a long scene with dialogue.",
                              "Write a chapter over a thousand words long.","I'd like a long passage.",
                              "Give me a full chapter of fiction.","I'd like a chapter of 1200 words or more."])
            yield turns(request+" "+r.choice([f"Include {a} and the {item}.",f"Let it feature {a} and the {item}."]),text)

    def imagined(shard):
        for rec in records(shard,["format","text"]):
            if rec["format"] not in ("story_children","story_life_lessons","story_morality"):
                continue
            text=rec["text"].strip()
            if len(text)<540 or not suitable(text,9200) or WEAK.search(text):
                continue
            words=re.findall("[A-Za-z]+",text)
            identities=[w for w in dict.fromkeys(words) if w in KNOWN and words.count(w)>=3]
            if not identities:
                continue
            a=identities[0]
            if r.random()<.42:
                novel=invent(r)
                text=re.sub(r"\b"+a+r"\b",novel,text)
                a=novel
            if len(identities)>1 and r.random()<.8:
                a+=" and "+identities[1]
            kind="a long story" if len(text.split())>=800 else "a story"
            request=r.choice([f"Make up {kind} about {a}.",f"I'd like {kind} about {a}.",
                              f"Write {kind} with {a}.",f"Please tell {kind} about {a}."])
            yield turns(request,text)

    yield from interleave(r,{"older":(5,older()),"longform":(1,longform()),
                             "imagined":(31,chain(imagined("cosmos1"),imagined("cosmos0"))),
                             "fresh":(48,fresh(r)),"authored":(15,original(r))})


def samples(group,counts):
    r=Random(8354031+PARTS.index(group))
    reject=forbidden()
    seen=set().union(*(reserved(genre)[0] for genre in ("chat","lessons","fiction")))
    stream=dict(discussion=discussion,library=library,changes=reason)[group](r)
    for tag,visit in stream:
        k=signature(visit)
        if k in seen:
            counts["overlap"]+=1
            continue
        if reject(visit):
            counts["excluded"]+=1
            continue
        assert len(visit)%2==0 and all(who==("user","assistant")[j%2] and t for j,(who,t) in enumerate(visit))
        seen.add(k)
        counts[tag]+=1
        counts[tag+"_bytes"]+=sum(len(t.encode()) for _,t in visit)
        counts[tag+"_words"]+=sum(len(t.split()) for who,t in visit if who=="assistant")
        counts["long"]+=any(w=="assistant" and len(t.split())>=1200 for w,t in visit)
        yield visit


if __name__=="__main__":
    sources()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups",nargs="+",choices=PARTS)
    parser.add_argument("--parts",type=int,default=3)
    parser.add_argument("--part",type=int,default=8000000)
    args=parser.parse_args()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for group in args.groups:
        make(group,args.parts,codec,args.part,sampler=samples)
