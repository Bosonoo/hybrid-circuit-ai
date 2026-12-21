"""UNDERPRINT. Change a single earlier word under four otherwise identical suffixes."""
from carbon_cases import (PARENT,ARM,SEED,J,PHASE,WHICH,REPLIES,LIMIT,symbol,clean,LEX,
                          TAG as STUDY,BRANCHES as PRIOR,prepare as later,ELSE)
from carbon_cases import scenes,assessment

TAG="v2underprint"+PHASE+ARM+str(SEED)
SPLIT=146
BACKGROUNDS=("exact","restore","a","b")
WORDS=("Fred","Beth")
MARKS=("unchanged","f","b")
CONDITIONS=[(k,a) for a in MARKS for k in BACKGROUNDS]
BRANCHES=[k+"_"+a for k,a in CONDITIONS]
INTERVALS=(1,32,256,1024,2048,LIMIT-SPLIT-2)


def prepare(codec,sample,control):
    suffixes,sites=later(codec,sample)
    doc=sample["draft"]
    text,ids=doc["text"],doc["ids"]
    err=clean(control["restore"],WHICH[0])
    assert err and clean(control["restore"],WHICH[1])==err
    words=list(LEX.finditer(text))
    token=words[90]
    assert len(words)==2473 and token[0].lower()==err
    assert sum(w[0].lower().removesuffix("'s")==err for w in words)==1
    choices=[token[0],*WORDS]
    enc=lambda a:[k+8 for k in codec.encode(" "+a).ids]
    assert all(len(enc(s))==2 for s in choices)
    assert all(w.lower() not in text.lower() for w in WORDS)
    assert ids[SPLIT:SPLIT+2]==enc(choices[0]) and sites[0]>SPLIT+2
    assert text[token.start()-1]==" "
    arms={}
    for k,b in zip(BRANCHES,CONDITIONS,strict=True):
        bg,change=b
        original=ids[:sites[0]]+suffixes[bg]
        plain=codec.decode([u-8 for u in original])
        new=choices[MARKS.index(change)]
        target=original[:SPLIT]+enc(new)+original[SPLIT+2:]
        assert len(target)==len(ids)==LIMIT and target[:SPLIT]==ids[:SPLIT]
        assert codec.decode([u-8 for u in target])==plain[:token.start()]+new+plain[token.end():]
        assert target[SPLIT+2:]==original[SPLIT+2:]
        arms[k]=target[SPLIT:]
    assert arms[BRANCHES[0]]==ids[SPLIT:]
    return arms


def summary(earlier,generated):
    assert set(generated)==set(BRANCHES)
    fallback=clean(earlier["restore"],WHICH[0])
    dominant=clean(earlier["exact"],WHICH[0])
    assert fallback and dominant and fallback!=dominant
    def name(response):
        word=clean(response,"name")
        return {fallback:"fallback",dominant:"later",WORDS[0].lower():"f",
                WORDS[1].lower():"b",list(scenes())[J]["name"].lower():"requested"}.get(word,
                  "other" if word else "nonword")
    records=[]
    aliases={}
    for key,(bg,mark) in zip(BRANCHES,CONDITIONS,strict=True):
        old=earlier[bg]
        row=generated[key]
        assert set(row)==set(old)==set(REPLIES)
        if mark=="unchanged":
            assert row==old
        altered=[k for k in REPLIES if (row[k]["ids"],row[k]["reason"])!=(old[k]["ids"],old[k]["reason"])]
        harm=sum(int(k in ELSE) for k in altered)
        tags={}
        for c,q in zip(("change","discussion"),WHICH,strict=True):
            s=row[q]
            z=(tuple(s["ids"]),s["reason"])
            aliases.setdefault(z,len(aliases)+1)
            tags[c]=name({"name":s})
            tags[c+"_id"]=aliases[z]
            tags[c+"_changed"]=int(q in altered)
        records.append(dict(branch=key,background=bg,early=mark,**tags,
            switches=len(altered)-harm,other_damage=harm,
            follows=int(mark!="unchanged" and tags["change"]==tags["discussion"]==mark)))
    tests={m:sum(row["follows"] for row in records if row["background"]!="exact" and row["early"]==m)
               for m in MARKS[1:]}
    spoiled=sum(r["other_damage"] for r in records)
    exact=sum(r["switches"] for r in records if r["background"]=="exact")
    n=sum(r["switches"] for r in records)
    return records,dict(cases=1,conditions=len(records),changes=n,control=exact,other_damage=spoiled,
        contacts=LIMIT,first=tests["f"],second=tests["b"],passes=int(min(tests.values())>=2 and not exact and not spoiled))
