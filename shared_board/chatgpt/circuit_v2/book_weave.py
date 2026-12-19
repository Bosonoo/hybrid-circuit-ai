"""Reproducible V2WEAVE lessons. Scoring questions are exclusion keys only."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import chain
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_shelves import load,SHELVES,chapters
from book_chronicle import (forbidden,discussion,interleave,turns,fresh,longform,
                            make,ROOT,Tokenizer,signature,reserved,invent,WEAK)
from book_work import practice
from scope_cases import cases as known
from north_cases import cases as blind,NAMES

PARTS={"dialogues":2,"novellas":1,"counterfacts":3}
SALT=62091177


def key(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.lower()))


@lru_cache(1)
def restrictions():
    old=forbidden()
    banned={key(s) for _,_,visits,_ in known() for s in visits}
    banned.update(key(s) for _,_,_,visits,_ in blind() for s in visits)
    held=re.compile(r"\b(?:"+"|".join(map(re.escape,NAMES))+r")\b",re.I)
    def reject(session):
        return (old(session) or any(held.search(text) or (who=="user" and key(text) in banned)
                                    for who,text in session))
    return reject


def longbook(r):
    # A chapter is a single continuous assistant turn. No outline, output
    # length, next name, position, ending or category is sent as a label.
    samples=list(chapters(SHELVES))
    r.shuffle(samples)
    for example in samples:
        body=example["text"]
        if WEAK.search(body):
            continue
        names=example["names"][:2]
        person=names[0]
        if r.random()<.46:
            variant=invent(r)
            if variant not in body and len(variant)>=3:
                body=re.sub(r"\b"+re.escape(person)+r"\b",variant,body)
                names=[variant]+names[1:]
        title=" and ".join(names)
        item=r.choice(example["nouns"])
        begin=r.choice(["Tell a long story","Write me a whole chapter","Give me a long piece of fiction",
                        "I'd like a long chapter","Write a story of at least 1200 words",
                        "I want a long scene with some dialogue","Please write a long story",
                        "Make up a lengthy story","Tell me a full story, at least a thousand words"])
        details=r.choice([f" with {title} in it. Include the {item}.",
                          f". Mention {title} and the {item}.",
                          f" featuring {title}. It should involve the {item}.",
                          f" about {title}. Include a reference to the {item}."])
        if r.random()<.12:
            yield turns(f"I have an idea involving {title} and the {item}. Ask about the length.",
                        "How long should the story be?",begin+".",body)
        else:
            yield turns(begin+details,body)


def fiction(r):
    # Long excerpts occur only once in the constructed split. Prior practices
    # may already have included the first three shelves. The overlap test
    # covers this run's full lineage.
    yield from interleave(r,{"book":(19,longbook(r)),"short":(81,fresh(r)),"complete":(2,longform())})


def lessons(group,counters):
    r=Random(SALT+list(PARTS).index(group))
    reject=restrictions()
    seen=set().union(*(reserved(genre)[0] for genre in ("chat","lessons","fiction")))
    stream={"dialogues":discussion,"novellas":fiction,"counterfacts":practice}[group](r)
    for k,s in stream:
        assert len(s)%2==0 and all(who==("user","assistant")[j%2] and t for j,(who,t) in enumerate(s))
        sig=signature(s)
        if sig in seen:
            counters["duplicate"]+=1
            continue
        if reject(s):
            counters["excluded"]+=1
            continue
        seen.add(sig)
        counters[k]+=1
        counters[k+"_bytes"]+=sum(len(t.encode()) for who,t in s)
        counters["long"]+=any(who=="assistant" and len(t.split())>=1200 for who,t in s)
        counters["multi"]+=len(s)>2
        yield s


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups",nargs="+",choices=list(PARTS))
    args=parser.parse_args()
    load()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for k in args.groups:
        make(k,PARTS[k],codec,8000000,sampler=lessons)
