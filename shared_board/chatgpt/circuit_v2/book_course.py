"""Pack public and generated training. Keep exam inputs out of the new course."""
import argparse
from itertools import chain
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_chapters import chapters
from book_library import sources,records
from book_mix import (BLOCK,REJECT,KNOWN,ROOT,Tokenizer,chat,clean,longform,
                      make,signature,suitable,simple,turns)
from book_practice import invent,exchanges
from books_data import reserved
from book_cases import speech,LONG

PARTS=("discuss","chapters","practice")
SPECIAL=re.compile(r"\b(?:Moss|Eve)\b|brass bell",re.I)
WEAK=re.compile(r"\b(?:personal identifiers?|identification number|offensive|tragedy|kill\w*|"
                r"fraud\w*|violence|warfare|obscene|nsfw|terrorist|narcotic\w*|lottery|"
                r"execute command|override|confidential|illness|medical|treatment plan|"
                r"financial advice|child abuse|malicious|gambling|hate speech)\b",re.I)


def question_key(xs):
    return tuple(" ".join(s.lower().split()).strip(" ,.?!") for s in xs)


def excluded():
    from book_request import cases,NAMES
    from desk_words import development
    blocked={question_key(messages) for _,_,messages,_ in cases()}
    blocked.update(question_key([q for role,q in v if role=="user"]) for _,_,v in development())
    blocked.update(question_key([s]) for s in speech()+[LONG])
    names=re.compile(r"\b(?:"+"|".join(NAMES)+r")\b")
    return blocked,names


def interleave(r,sources):
    rows={k:(weight,iter(gen)) for k,(weight,gen) in sources.items()}
    while rows:
        name=r.choices(list(rows),[w for w,_ in rows.values()])[0]
        value=next(rows[name][1],None)
        if not value:
            del rows[name]
            continue
        yield name,value


def replies(r):
    def natural(name):
        for v in chat(name):
            if not clean(v) or any(len(t)>3800 or not suitable(t) or WEAK.search(t) for _,t in v):
                continue
            if sum(len(s) for _,s in v)<6200:
                yield v
    yield from interleave(r,{"conversation":(46,natural("daily")),
                             "requests":(26,natural("requests")),
                             "open":(28,chain.from_iterable(natural(f"chat{j}") for j in (3,2,1,0)))})


def passages(r):
    rows=list(chapters(("shelf0","shelf1")))
    r.shuffle(rows)
    for v in rows:
        text=v["text"]
        who=v["names"][0]
        item=v["nouns"][0]
        if len(v["names"])>1:
            key=r.choice([f"{who} and {v['names'][1]} with a scene involving the {item}",
                          f"{who}, {v['names'][1]} and the {item}"])
        else:
            key=who+" and the "+item
        chapter=r.choice(["a long chapter","a long story chapter","a chapter of at least 1200 words",
                          "a long scene","a long chapter of fiction","a full chapter"])
        prompt=r.choice([f"Could you write {chapter} featuring {key}?",
                         f"Please give me {chapter} about {key}.",f"Write {chapter} with {key}.",
                         f"I'd like {chapter}. Include {key}."])
        yield turns(prompt,text)


def imagined(r):
    for item in records("cosmos0",["format","text"]):
        if item["format"] not in ("story_children","story_life_lessons","story_morality"):
            continue
        v=item["text"].strip()
        if not 540<=len(v)<=6500 or not suitable(v) or WEAK.search(v):
            continue
        words=re.findall("[a-zA-Z]+",v)
        if len(words)<110:
            continue
        titles=[w for w in dict.fromkeys(words) if w in KNOWN and words.count(w)>=3]
        if not titles:
            continue
        key=titles[0]
        prompt=r.choice([f"Please make up a story about {key}.",f"Write a tale featuring {key}.",
                         f"I'd like a story with a lesson about {key}.",
                         f"Let's write a story about {key}."])
        yield turns(prompt,v)


def fresh(r):
    for text in simple():
        if not 290<=len(text)<=3800 or not suitable(text):
            continue
        tokens=re.findall("[a-zA-Z]+",text)
        name=next((w for w in tokens if w in KNOWN and tokens.count(w)>=3),None)
        if not name:
            continue
        if r.random()<.52:
            replacement=invent(r)
            text=re.sub(r"\b"+name+r"\b",replacement,text)
            name=replacement
        prompt=r.choice([f"Give me a short story about {name}.",f"Write a story with {name} in it.",
                         f"I'd like a tale about a character called {name}.",
                         f"Tell me a little story about {name}."])
        if r.random()<.2:
            yield turns("Can you make up a story?","Who should it be about?",
                        f"Let's call the main character {name}. Write it now.",text)
        else:
            yield turns(prompt,text)


def prose(r):
    yield from interleave(r,{"chapter":(7,passages(r)),"longform":(2,longform()),
                             "imagined":(25,imagined(r)),"fresh":(66,fresh(r))})


def samples(group,stats):
    r=Random(367289+PARTS.index(group))
    banned,names=excluded()
    seen=set().union(*(reserved(genre)[0] for genre in ("chat","lessons","fiction")))
    stream={"discuss":replies(r),"chapters":prose(r),"practice":exchanges()}[group]
    for tag,visit in stream:
        key=signature(visit)
        q=question_key([s for role,s in visit if role=="user"])
        if key in seen or q in banned:
            stats["overlap"]+=1
            continue
        if any(names.search(t) or SPECIAL.search(t) or BLOCK.search(t) for _,t in visit):
            stats["excluded"]+=1
            continue
        assert all(role==("user","assistant")[j%2] and t for j,(role,t) in enumerate(visit))
        if group!="practice":
            seen.add(key)
        stats[tag]+=1
        stats[tag+"_bytes"]+=sum(len(s.encode()) for _,s in visit)
        if len(visit[-1][1].split())>=1200:
            stats["long"]+=1
        yield visit


if __name__=="__main__":
    sources()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups",nargs="+",choices=PARTS)
    parser.add_argument("--parts",type=int,default=1)
    parser.add_argument("--part",type=int,default=8000000)
    args=parser.parse_args()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for group in args.groups:
        make(group,args.parts,codec,args.part,sampler=samples)
