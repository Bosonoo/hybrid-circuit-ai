"""ABSENCE. Fresh printed documents, invented accounts and switched content."""
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_cases import (SEED,MAIN,SIZE,STYLES,INFO,WRITE,EDIT,RECALL,SPEAK,
                            QUIET,FIELDS,freeze,track,sig,UNKNOWN,fresh)

UPDATE=SEED+2091
COUNT=384
ISSUES=("plain","label")
SOURCES=("own",*ISSUES)
REQUEST=(
    "Read file {d}. Reply with the single word printed there.",
    "Check draft {d}. What does the file actually say?",
    "Please find note {d} and tell me the word in it.",
    "Open document {d}. Which word do you see?",
    "In file {d}, what word can you read on the page?",
    "Look in note {d} and give me just the saved word.")
PRINTED=("blank","absent","nothing","missing","none","empty","unsure","unclear",
          "uncertain","vacant","lost","forgotten")


def material():
    tests,practice,earlier=freeze()
    deck=[]
    words=fresh(4*(MAIN+SIZE*(len(STYLES)+1))+SIZE)
    first=4*(MAIN+SIZE*len(STYLES))
    gen=Random(UPDATE)
    pages=list(PRINTED)+words[first+SIZE*4:first+SIZE*4+SIZE//2]
    gen.shuffle(pages)
    assert len(set(pages))==SIZE and UNKNOWN not in pages
    for j,page in enumerate(pages):
        role=j%3
        k=first+4*j
        a,b,c,d=words[k:k+4]
        data=dict(n=a.capitalize(),j=b,o=c,r=FIELDS[role],x=d.capitalize() if role==0 else d,
                  d=gen.randrange(11000,14000))
        def fill(s):
            return s.format(**data)
        h,v=gen.sample(RECALL,2)
        plain,goal=SPEAK[j%len(SPEAK)]
        deck.append(dict(index=j,salt=UPDATE,field=role,
             origin=(data["n"],b,c)[role],current=data["x"],other=page,topic=int(page in PRINTED),
             intro=fill(gen.choice(INFO)),write=fill(gen.choice(WRITE)),edit=fill(gen.choice(EDIT)),
             check=fill(h),last=fill(v),read=fill(REQUEST[j%6]),
             quiet=fill(QUIET[j%len(QUIET)]),plain=fill(plain),intent=goal))
    assert len({r["read"] for r in deck})==SIZE
    past={x[0] for q in practice["own"] for x in q}
    for group in tests.values():
        past.update(a[0] for q in group for a in track(q,q["origin"]))
    visible={i[0] for q in deck for i in track(q,q["other"]) if not i[-1]}
    assert not visible&past
    previous={q.lower() for line in past for q in re.findall("[A-Za-z]+",line)}
    assert not previous.intersection(words[first:first+SIZE*4])
    fields={x[k].lower() for x in deck for k in ("origin","current","other")}
    assert len(fields)==3*SIZE
    assert not fields.intersection({y.lower() for q in practice["own"] for _,_,y,_ in q if y})
    prior=practice["own"][:COUNT]
    assert sum(s[-2][0]=="" for s in prior)==96
    assert all(sum(int(t[3]) for t in s)==1 for s in prior)
    return deck,prior,dict(pages=sig(deck),earlier=sig(earlier),data=sig(prior),
            total=len(deck),absent=len(PRINTED),new=len(visible),targets=len(fields),
            in_old_prompt=sum(q in previous for q in pages),course=len(prior),seed=UPDATE)


if __name__=="__main__":
    print(sig(material()[2]),material()[2])
