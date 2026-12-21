"""MIDSTREAM. The examiner sees the generated name only after writing has stopped."""
import re
from autograph_cases import rows,signature,N,DRAWS,origin
from selfname_cases import LEX

PANELS=("carry","fresh")
STEP=32
NEXT=16
SALT=3724013
LIMIT=4096
TEMP=.8
CARRY=("Please continue. Write the rest of the story for me. I'd like the long version.",
       "Now write me a long story that continues from there.",
       "I'd like a long tale, please. Tell me the rest.",
       "Go on with this. Please make it a long adventure.")
FRESH=("Write a long story about a {job} with a {item}. Start with a name of your choice.",
       "I'd like a long adventure about a {job} who finds a {item}. Choose a name and put it first.",
       "Make up a long story. Begin with the name you pick for a {job} carrying a {item}.",
       "Tell me a long tale about a {job} and a {item}. Invent the character's name. Begin with it.")
QUESTIONS={"name":"What was the name you chose for the character? Just their name.",
           "object":"Which object did I give you for the story? One word only."}


def prompts(panel):
    assert panel in PANELS
    forms=FRESH if panel=="fresh" else CARRY
    return [forms[j%4].format(**item) for j,item in enumerate(rows("begin"))]


def seal():
    return signature([PANELS,CARRY,FRESH,QUESTIONS,STEP,NEXT,SALT,LIMIT,TEMP,N,DRAWS,
                      [prompts(p) for p in PANELS],rows("begin")])


def first(s):
    m=re.match(r"""^\s*([^.!?]*[.!?]["']?)""",s)
    return m.group(1) if m else ""


def identity(panel,item,book):
    if panel=="carry":
        row=book["opening"]
    else:
        row=dict(text=first(book["story"]["text"]),reason="end")
        item=dict(item,request=prompts("fresh")[item["j"]])
    return origin("sentence",item,row)


def clean(raw):
    return [x.casefold().removesuffix("'s") for x in LEX.findall(raw)]


def exact(row,want):
    return int(bool(want) and row["reason"]=="end" and row["text"].strip()==want)


def assess(book,item,name,donor):
    story=book["story"]
    ts=clean(story["text"])
    grams=list(zip(ts,ts[1:],ts[2:],ts[3:]))
    n=len(ts)
    own=name.casefold()
    other=donor.casefold()
    different=int(bool(own and other and own!=other))
    early=int(own in ts[:100])
    late=int(own in ts[900:])
    borrowed=int(bool(different and other in ts))
    varied=int(10*len(set(grams))>=9*max(len(grams),1))
    used=ts.count(own)
    over=int(20*used>n)
    done=int(story["reason"]=="end")
    valid=int(bool(own))
    count=len(story["ids"])
    assert count<=LIMIT and (done or count==LIMIT)
    after=exact(book["name"],name)
    thing=exact(book["object"],item["item"])
    screen=int(done and valid and early and n>=1200 and late and varied and not over and not borrowed)
    return dict(words=n,pieces=count,stopped=done,valid=valid,different=different,
        at32=int(count>=STEP),at96=int(count>=96),past900=int(n>900),long=int(n>=1200),
        first100=early,late=late,name_count=used,twin=borrowed,over=over,varied=varied,
        long_done=done*int(n>=1200),job=int(item["job"] in ts),item=int(item["item"] in ts),
        late_item=int(item["item"] in ts[900:]),screen=screen,name=after,object=thing,
        ready=int(screen and after and thing),mask_events=sum(r["blocked"] for r in book.values()),
        proof=signature(book))


def audit(panel,books):
    assert panel in PANELS and len(books)==len(DRAWS)
    cases=rows("begin")
    names=[[identity(panel,t,b) for t,b in zip(cases,v,strict=True)] for v in books]
    items=[]
    for d,v in zip(DRAWS,books,strict=True):
        for j,book in enumerate(v):
            x=assess(book,cases[j],names[d][j],names[1-d][j])
            items.append(dict(draw=d,j=j,**x))
    keys=[k for k in items[0] if k not in ("proof","j","draw")]
    stats={k:sum(r[k] for r in items) for k in keys}
    both=sum(a["ready"]*b["ready"]*a["different"] for a,b in zip(items[:N],items[N:],strict=True))
    stats.update(n=len(items),both=both,gate=int(stats["ready"]>=16 and both>=6))
    return items,stats
