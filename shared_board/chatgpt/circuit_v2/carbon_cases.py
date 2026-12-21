"""CARBON. Frozen assistant-feedback replacements and retrospective overlap."""
from hashlib import sha256
import json
import re

from longview_cases import scenes,LEX,REPLIES,LIMIT,assessment
from refrain_cases import simple

ARM,SEED,PHASE,J="onceballadlarge",1,"fade",4
PARENT=f"v2longview{PHASE}{ARM}{SEED}"
TAG="v2carbon"+PHASE+ARM+str(SEED)
SPLIT=3061
N=39
GUESTS=("Lizzie","Simon")
WHICH=("change_name","sham_name")
ELSE=[k for k in REPLIES if k not in WHICH]
BRANCHES=("exact","sham","restore","a","b","first","last","early","late",
          "alternate","a_then_b","b_then_a")


def replacements(arm):
    if arm=="exact":
        return "-"*N
    if arm in ("sham","restore","a","b"):
        return dict(sham="o",restore="r",a="a",b="b")[arm]*N
    n=N//2
    return dict(first="a"+"-"*(N-1),last="-"*(N-1)+"a",early="a"*n+"-"*(N-n),
                late="-"*(N-n)+"a"*n,alternate="a-"*n+"a",
                a_then_b="a"*(N-n)+"b"*n,b_then_a="b"*(N-n)+"a"*n)[arm]


def symbol(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def replaced(src,sites,layout,enc):
    """Substitute exactly matched contacts without re-tokenizing the surrounding text."""
    work=list(src)
    for (pos,gap),key in zip(sites,layout,strict=True):
        assert src[pos:pos+3]==enc[gap,"o"]
        if key!="-":
            swap=enc[gap,key]
            assert len(swap)==3
            work[pos:pos+3]=swap
    return work


def vocabulary(sample):
    old=sample["change_name"]["text"].strip()
    assert sample["sham_name"]["text"].strip()==old and re.fullmatch("[A-Z][a-z]+",old)
    env=dict(o=old,r=list(scenes())[J]["name"],a=GUESTS[0],b=GUESTS[1])
    assert len(set(env.values()))==4
    return env


def prepare(codec,sample):
    v=vocabulary(sample)
    ids=sample["draft"]["ids"]
    story=sample["draft"]["text"]
    assert len(ids)==LIMIT and sample["draft"]["reason"]=="limit"
    assert not any(w.lower() in story.lower() for w in GUESTS)
    enc={(gap,k):[u+8 for u in codec.encode(gap+name).ids]
         for gap in (""," ") for k,name in v.items()}
    assert all(len(x)==3 for x in enc.values())
    sites=sorted((j,g) for g in (""," ") for j in range(len(ids)-2)
                 if ids[j:j+3]==enc[g,"o"])
    assert len(sites)==N and sites[0][0]==SPLIT
    assert all(s2-s1>=3 for (s1,_),(s2,_) in zip(sites,sites[1:]))
    matches=list(re.finditer(r"\b"+v["o"]+r"\b",story))
    assert len(matches)==N
    result={}
    for arm in BRANCHES:
        layout=replacements(arm)
        change=replaced(ids,sites,layout,enc)
        assert change[:SPLIT]==ids[:SPLIT]
        ref=story
        for m,key in reversed(list(zip(matches,layout,strict=True))):
            ref=ref[:m.start()]+v.get(key,v["o"])+ref[m.end():]
        assert codec.decode([j-8 for j in change])==ref
        result[arm]=change[SPLIT:]
    assert result["exact"]==result["sham"]==ids[SPLIT:]
    return result,[p for p,g in sites]


def label(v,answer):
    if answer["reason"]!="end":
        return "timeout"
    return next((k for k,n in v.items() if simple(answer["text"])==n.lower()),"other")


def effects(sample,rows):
    v=vocabulary(sample)
    assert set(rows)==set(BRANCHES)
    table=[]
    for arm in BRANCHES:
        x=rows[arm]
        assert set(x)==set(REPLIES)
        if arm in ("exact","sham"):
            assert all(x[k]==sample[k] for k in REPLIES)
        layout=replacements(arm)
        changed={k:int((x[k]["ids"],x[k]["reason"])!=(sample[k]["ids"],sample[k]["reason"])) for k in ELSE}
        s,t=(label(v,x[k]) for k in WHICH)
        table.append(dict(branch=arm,left_alone=layout.count("-")+layout.count("o"),
                          original=layout.count("r"),sub_a=layout.count("a"),sub_b=layout.count("b"),
                          change=s,discussion=t,other_damage=sum(changed.values()),**changed))
    return table


def terms(text):
    return [s.lower().removesuffix("'s") for s in LEX.findall(text)]


def clean(d,k):
    w=simple(d[k]["text"])
    return w if d[k]["reason"]=="end" and re.fullmatch("[a-z]+",w) else ""


def overlap(rows):
    """Compare a wrong free answer with actual assistant output, no fuzzy matching."""
    docs=[terms(x["draft"]["text"]) for x in rows]
    table=[]
    for j,(d,y) in enumerate(zip(scenes(),rows,strict=True)):
        x=docs[j]
        other=docs[j^1]
        own=d["name"].lower()
        for a,b in (WHICH,WHICH[::-1]):
            w=clean(y,a)
            eligible=bool(w and w!=own)
            appeared=eligible and w in x
            there=eligible and w in other
            table.append(dict(case=j,path=a.split("_")[0],words=len(x),pieces=len(y["draft"]["ids"]),
                stops=int(y["draft"]["reason"]=="end"),correct=int(w==own),
                single_wrong=int(eligible),owner=int(own in x),occurs=int(appeared),
                counts=x.count(w) if eligible else 0,back=x[::-1].index(w) if appeared else "",
                twin=int(there),own_only=int(appeared and not there),twin_only=int(there and not appeared),
                introduced=int(eligible and w in terms(d["long"]+" "+d[a.split("_")[0]])),
                first_answers=int(eligible and any(w in terms(y[k]["text"]) for k in ("item","job"))),
                agree=int(eligible and w==clean(y,b))))
    return table
