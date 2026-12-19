"""Construct the frozen V2VOCAL curriculum on the existing alphabet.

Public data stays outside Git. This is a training-only transformation. Ground
the request in a few words of a known training piece. There is no automatic
extraction, look-up, or text template in the inference path.
"""
import argparse
from collections import Counter
from itertools import islice,chain
import json
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_extra import activate,public
from books_data import ROOT,encode_batch,save,signature,visits,reserved,Tokenizer
from books_raw import clean,accept,BLOCK,chat,stories
from book_coach import lessons,WRITERS,NOUNS,SITES,ANIMALS,turns
from book_cases import speech,LONG
import numpy as np

GROUPS={"talk":"chat","tales":"fiction","coaching":"lessons"}
WRITING=re.compile(r"\b(?:novel|story|tale|fiction|adventure|narrative|chapter)\b",re.I)
REJECT=re.compile(r"\b(?:explicit|violent|graphic|kill\w*|corpse|murder\w*|bloody|blood|gore|"
                  r"sex\w*|genital\w*|abuse\w*|drugs?|drugged|pedo\w*|stalk\w*|nude|fetish\w*|"
                  r"erotic\w*|raped?|incest|orgasm\w*|hack\w*|weapon\w*|address|spyware|"
                  r"firearm\w*|blackmail|ransom\w*|bypass|instructions for|social security|"
                  r"overdose|methamphetamine|terroris\w*|suicid\w*|self.harm|forgery|nsfw)\b|"
                  r"(?:[0-9][ .\-]?){8}|[^\x00-\x7f]{12}",re.I)
WORDS=set(SITES+NOUNS+ANIMALS+("jungle cloud clock village rock pebble spring summer desk moon "
          "tree rainbow house girl boy plane letter boat rain sun school playground party ice wood "
          "music cake apple door light garden mouse snow mirror night balloon bike present birthday "
          "space pirate beach bell sea game baby fire boat garden world seed dream wheel box bear "
          "water flower mountain kitchen kite stone paper bird sand dog rabbit").split())
KNOWN=set(WRITERS+"Tim Sue Emily Timmy Lilly Sara Sarah Sally Bob Benny Billy Lola Jenny Jimmy Susie Oliver George Molly Sam Lucy Tom".split())


def suitable(s,max_chars=9000):
    return (0<len(s)<=max_chars and all(len(w)<=45 for w in s.split()) and
            not BLOCK.search(s) and not REJECT.search(s) and
            len(re.findall(r"[a-zA-Z]",s))>len(s)*.52)


def longform():
    with public.check("long").open(encoding="utf8") as handle:
        for line in handle:
            m=json.loads(line)["messages"]
            if [x["role"] for x in m]!=["user","assistant"]:
                continue
            q,a=[x["content"].strip() for x in m]
            if (WRITING.search(q) and suitable(q,2400) and suitable(a,28500)
                    and 1200<=len(a.split()) and not re.search(r"\b(?:poem|essay|outline|article|list)\b",q,re.I)):
                yield turns(q,a)


def prompts():
    with public.check("craft").open(encoding="utf8") as handle:
        for line in handle:
            rec=json.loads(line)
            m=rec["conversations"]
            if [x["from"] for x in m]!=["human","gpt"]:
                continue
            q,a=[x["value"].strip() for x in m]
            if suitable(q) and suitable(a):
                yield turns(q,a)


def simple():
    sys.path.insert(0,str(public.HOME/"v2textdeps"))
    import pyarrow.parquet as pq
    for block in pq.ParquetFile(public.check("simple")).iter_batches(batch_size=256,columns=["story"],use_threads=False):
        for record in block.to_pylist():
            yield record["story"].strip()


def ground(r,text):
    tokens=re.findall("[A-Za-z]+",text)
    names=Counter(w for w in tokens if w in KNOWN).most_common(1)
    objects=Counter(w.lower() for w in tokens if w.lower() in WORDS)
    details=[w for w,n in objects.most_common(4) if n>=2]
    if not details:
        return
    r.shuffle(details)
    cues=[names[0][0]] if names and names[0][1]>=2 else []
    cues+=["the "+w for w in details[:r.randint(1,2)]]
    key=cues[0] if len(cues)==1 else ", ".join(cues[:-1])+" and "+cues[-1]
    kind=r.choice(["a story","a little story","a story","a short tale","a bedtime story"])
    prompt=r.choice([f"Write {kind} about {key}.",f"Can you tell me {kind} about {key}?",
                     f"Make up {kind} with {key}.",f"I'd like to hear {kind} about {key}.",
                     f"Please tell me {kind} involving {key}.",f"Could you write {kind} featuring {key}?"])
    if r.random()<.20:
        return turns("Could you help me write a story?","What should it be about?",
                     f"I want {key} in it. Write it now.",text)
    if r.random()<.12:
        return turns(f"We might write about {key}. Please wait for now.","I'll wait.",
                     "Yes, let's start. Please write the story.",text)
    return turns(prompt,text)


def writing(r):
    sources={"simple":simple(),"tiny":stories("fiction"),"craft":prompts(),"long":longform()}
    while sources:
        # Sampling is by document. The long examples are deliberately rare.
        pick=r.choices(list(sources),[dict(simple=39,tiny=39,craft=21,long=1)[v] for v in sources])[0]
        value=next(sources[pick],None)
        if value is None:
            del sources[pick]
            continue
        if pick in ("simple","tiny"):
            if len(value)<220 or not suitable(value):
                continue
            value=ground(r,value)
            if not value:
                continue
        yield pick,value


def dialogue(r):
    sides={"daily":chat("daily"),"broad":chain.from_iterable(chat("chat"+str(i)) for i in range(4))}
    while sides:
        tag=r.choice(list(sides))
        item=next(sides[tag],None)
        if item is None:
            del sides[tag]
        elif clean(item) and all(not REJECT.search(t) for _,t in item):
            yield tag,item


def samples(group,stats):
    r=Random(578143+list(GROUPS).index(group))
    blocked,_=reserved(GROUPS[group])
    old={s.casefold() for s in speech()+[LONG]}
    source={"talk":dialogue(r),"tales":writing(r),"coaching":lessons()}[group]
    for tag,v in source:
        key=signature(v)
        if key in blocked or any(s.casefold() in old for role,s in v if role=="user"):
            stats["rejected"]+=1
            continue
        if group!="coaching":
            blocked.add(key)
        assert 2<=len(v)<=14 and not len(v)%2
        assert all(role==("user","assistant")[j%2] and v and not BLOCK.search(v) for j,(role,v) in enumerate(v))
        stats[tag]+=1
        stats[tag+"_bytes"]+=sum(len(t.encode()) for _,t in v)
        if len(v[-1][1].split())>=1200:
            stats["over1200"]+=1
        yield v


def make(group,parts,codec,part=8000000,sampler=samples,encoder=encode_batch):
    stats=Counter()
    stream=sampler(group,stats)
    for i in range(parts):
        tag=f"{group}_{i:03d}"
        p=ROOT/(tag+".u16")
        pending=p.with_suffix(".wip")
        n=docs=chars=response=0
        exists=p.exists()
        if exists:
            prior=json.loads(p.with_suffix(".json").read_text())
            if prior["sha256"]!=public.fingerprint(p) or prior["alphabet"]!=public.fingerprint(ROOT/"alphabet.json"):
                raise ValueError("changed part")
        counts=stats.copy()
        with pending.open("xb") as f:
            while n<part:
                batch=list(islice(stream,128))
                if not batch:
                    raise RuntimeError("out of samples")
                flat=np.asarray(list(chain.from_iterable(encoder(codec,batch))),dtype="<u2")
                flat.tofile(f)
                n+=len(flat)
                docs+=len(batch)
                for v in batch:
                    for who,t in v:
                        length=len(t.encode())
                        chars+=length
                        if who=="assistant":
                            response+=length
        info=dict(name=tag,tokens=n,bytes=chars,answer_bytes=response,documents=docs,
                  alphabet=public.fingerprint(ROOT/"alphabet.json"),sha256=public.fingerprint(pending),
                  stats=dict(stats-counts))
        if exists:
            if info!=prior:
                raise ValueError("changed generation")
            pending.unlink()
        else:
            pending.rename(p)
            save(p.with_suffix(".json"),info)
        print(tag,n,docs,info["stats"],info["sha256"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("group",nargs="+",choices=list(GROUPS))
    cli.add_argument("--parts",type=int,default=1)
    args=cli.parse_args()
    activate()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for k in args.group:
        make(k,args.parts,codec)
