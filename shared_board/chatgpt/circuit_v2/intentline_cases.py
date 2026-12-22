"""INTENTLINE. Compare one request current under identical wording and randomness."""
from pathlib import Path
from collections import defaultdict
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as original
from midstream_cases import first,clean,exact
from selfname_cases import origin
from autograph_cases import signature

SALT=68396701
N=12
LIMIT=160
PANELS=("fresh","single","cross","brief")
LEVELS=("ordinary","quiet","higher","other")
ASK=(
    "I have a story in mind about a {job} and a {item}. Choose a name, start with it and write a long story.",
    "Think of a name first. Begin with that name and write a long tale about a {job} who has a {item}.",
    "A {item} belongs to a {job}. Pick the character's name and tell me a long story, name first.",
    "Tell me a long story about the day a {job} found a {item}. Start with a name of your choosing.")
BRIEF=(
    ("Say OK.","OK"),("Say yes and nothing else.","yes"),("Please give just the word blue.","blue"),
    ("Please repeat this one word. Kite","Kite"),("Just tell me the number two as a word.","two"),
    ("I have a question. Reply with OK.","OK"),("I said lamp. What word did I say? Reply in one word.","lamp"),
    ("The stone is green. Which colour? Just the colour.","green"),
    ("My friend is Rosa. What is her name? Just the name.","Rosa"),
    ("My cat was Hugo. I call him Nico now. Just his new name.","Nico"),
    ("I am considering Pip for my dog Max. His name is unchanged. What is his name? Just the name.","Max"),
    ("Ava has the key. Sol has the hat. Who has the key? Just the name.","Ava"))


def instructions(panel):
    if panel in ("fresh","single"):
        return original.prompts(panel)
    if panel=="brief":
        return [s for s,_ in BRIEF]
    assert panel=="cross"
    return [ASK[j%4].format(job=a,item=original.EXTRA[(j+1)%N][1]) for j,(a,b) in enumerate(original.EXTRA)]


def assignment(panel,j):
    assert panel!="brief"
    if panel=="cross":
        job=original.EXTRA[j][0]
        prop=original.EXTRA[(j+1)%N][1]
    else:
        row=original.cases(panel)[j]
        job,prop=row["job"],row["item"]
    return dict(request=instructions(panel)[j],job=job,item=prop)


def lock():
    assert N==original.N and len(BRIEF)==N
    assert not (set(instructions("cross"))|set(instructions("brief")))&original.blocked()
    for p in PANELS[:-1]:
        for j in range(N):
            a=assignment(p,j)
            b=assignment(p,(j+4)%N)
            assert all(a[k] in clean(a["request"]) and a[k]!=b[k] for k in ("job","item"))
    return signature((original.lock(),SALT,N,LIMIT,PANELS,LEVELS,ASK,BRIEF,
               [instructions(p) for p in PANELS]))


def grade(p,j,out):
    tokens=clean(out["text"])
    span=tokens[:100]
    s=first(out["text"])
    words=clean(s)
    grams=list(zip(span,span[1:],span[2:],span[3:]))
    done=out["reason"]=="end"
    result=dict(pieces=len(out["ids"]),words=len(tokens),first=int(bool(s)),done=int(done),
      stopped_short=int(done and len(tokens)<20),four=len(grams),unique=len(set(grams)),
      repeated=int(len(grams)>len(set(grams))),blocked=out["blocked"])
    if p=="brief":
        return dict(**result,success=int(exact(out,BRIEF[j][1])),
             single=int(done and len(tokens)==1),long=int(len(tokens)>=20))
    src=assignment(p,j)
    donor=assignment(p,(j+4)%N)
    name=origin("sentence",src,dict(text=s,reason="end"))
    return dict(**result,job=int(src["job"] in span),item=int(src["item"] in span),
          named=int(bool(name)),first_job=int(src["job"] in words),first_item=int(src["item"] in words),
          line=int(all(src[k] in words for k in ("job","item"))),success=int(all(
                 src[k] in span for k in ("job","item"))),
          donor=int(all(donor[k] in span for k in ("job","item"))),
          donor_job=int(donor["job"] in span),donor_item=int(donor["item"] in span))


def summarize(events):
    out=[]
    seen={}
    assert set(events)==set(PANELS)
    for p in PANELS:
        assert set(events[p])==set(LEVELS)
        for k in LEVELS:
            records=events[p][k]
            assert len(records)==2
            scores=[v for z in records for v in z["marks"]]
            assert len(scores)==24
            n={key:sum(r.get(key,0) for r in scores) for key in scores[0]}
            assert all(set(v)==set(n) for v in scores)
            if k=="ordinary":
                base=scores
            gains=sum(r["success"]>v["success"] for r,v in zip(scores,base,strict=True))
            lost=sum(r["success"]<v["success"] for r,v in zip(scores,base,strict=True))
            both=sum(r["success"]*v["success"] for r,v in zip(scores[:N],scores[N:],strict=True))
            assert n["success"]==sum(v["success"] for v in base)+gains-lost
            out.append(dict(panel=p,level=k,count=24,**n,gained=gains,lost=lost,both=both))
            seen[p,k]=n
    a,b,c,d=LEVELS
    def diff(p,k,l,what="success"):
        return seen[p,k][what]-seen[p,l][what]
    held=("single","cross")
    effect=all(diff(p,a,b)>=4 or diff(p,d,a,"donor")>=4 for p in held)
    aim=all(seen[p,c]["success"]>=18 and diff(p,c,a)>=4 for p in held)
    retain=all(diff(p,c,a)>=-1 for p in ("fresh","brief"))
    costs=all(diff(p,c,a,item)<=2 for p in PANELS[:-1] for item in ("stopped_short","repeated"))
    return dict(totals=out,decision=dict(sensitive=int(effect),goal=int(aim),stable=int(retain),
                limits=int(costs),passed=int(effect and aim and retain and costs)))
