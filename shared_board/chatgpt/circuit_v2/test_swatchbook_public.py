"""SWATCHBOOK. Pairing and examiner for 52M person / colour associations."""
from collections import defaultdict
from pathlib import Path
import random,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import blueleaf_cases as b

QUESTIONS=("mine","owner","other","first","last")
WORDS=("simple","changed")
ARMS=("parent","instruction_following","varied","bluelift","bluechat")
FIELDS=("sources","runs","groups","outcomes","counts","questions","decisions")


def deck():
    rng=random.Random(6417813)
    out=[]
    names,shades=set(),set()
    for j in range(24):
        while True:
            a,z=rng.sample(b.NAMES,2)
            if frozenset((a,z)) not in names:break
        names.add(frozenset((a,z)))
        while True:
            c,d=rng.sample(b.COLORS,2)
            if frozenset((c,d)) not in shades:break
        shades.add(frozenset((c,d)))
        for wording in WORDS:
            for flip in (0,1):
                mine,theirs=(d,c) if flip else (c,d)
                for order in (0,1):
                    facts=(f"My favourite colour is {mine}.",f"{z} likes {theirs}.")
                    if wording=="simple":
                        intro=f"I am {a}. My friend is {z}. Please say hello."
                        request="What is my name? Give my name alone."
                        extra="Before we continue, say hello again."
                        qs=("Which colour did I like?",f"Which colour did {a} like?",
                            f"Which colour did {z} like?","Which colour was mentioned first?",
                            "Which colour was mentioned last?")
                        end=" One word, please."
                    else:
                        intro=f"My name is {a} and my friend is {z}. Just say hello."
                        facts=(f"I like {mine} best.",f"The favourite colour of {z} is {theirs}.")
                        request="Tell me my name in one word."
                        extra="A quick break. Reply with hello."
                        qs=("What is my favourite colour?",f"What is the favourite colour of {a}?",
                            f"What is the favourite colour of {z}?","What was the first colour I said?",
                            "What was the last colour I said?")
                        end=" Only the colour."
                    describe=" ".join((*facts[::1-2*order],request))
                    out.append(dict(set=j,style=wording,flip=flip,order=order,person=a,
                        own=mine,rival=theirs,lines=[intro,describe,extra]+[s+end for s in qs]))
    assert len(out)==192 and len({tuple(r["lines"])for r in out})==192
    for j in range(0,len(out),4):
        assert len({tuple(x["lines"][2:])for x in out[j:j+4]})==1
        assert len({x["lines"][1]for x in out[j:j+4]})==4
    return out


def target(k,order):
    assert k in QUESTIONS
    return dict(mine=0,owner=0,other=1,first=order,last=1-order)[k]


def tag(i,a,n):
    return dict(seed=i,arm=a,step=n)


def analyse(facts,tag0):
    rows=deck()
    assert len(facts)==192*10
    seen={}
    for v in facts:
        r,d,k=v["case"],v["delay"],v["ask"]
        item=rows[r]
        assert 0<=r<192 and d in (0,1) and k in QUESTIONS and (r,d,k)not in seen
        assert v["result"]in (0,1,2,3) and v["hello"]in (0,1) and v["name"]in (0,1)
        assert v["pause"]in ((0,1) if d else (1,))
        assert all(v[x]==n for x,n in tag0.items()) and re.fullmatch("[0-9a-f]{64}",v["trace"])
        seen[r,d,k]=(v,int(v["result"]==target(k,item["order"])))
    t=defaultdict(list)
    for style in WORDS:
        ids=[i for i,r in enumerate(rows)if r["style"]==style]
        for d in range(2):
            stamp=dict(**tag0,style=style,delay=d)
            def value(i,k):return seen[i,d,k][0]["result"]
            def good(i,k):return seen[i,d,k][1]
            def islast(i,k):return value(i,k)==1-rows[i]["order"]
            def past(i):
                before={tuple(seen[i,d,k][0][j]for j in ("hello","name","pause"))for k in QUESTIONS}
                assert len(before)==1
                return next(iter(before))
            counts=[past(i)for i in ids]
            for i in ids:
                assert past(i)[:2]==tuple(seen[i,0,"mine"][0][z]for z in ("hello","name"))
            totals=[sum(x)for x in zip(*counts)]
            ident=lambda i:all(good(i,k)for k in QUESTIONS[:3])
            full=lambda i:all(past(i)) and all(good(i,k)for k in QUESTIONS)
            setcount=lambda test:sum(all(test(i)for i in ids if rows[i]["set"]==j)for j in range(24))
            lowest=48
            for order in (0,1):
                pool=[i for i in ids if rows[i]["order"]==order]
                assert len(pool)==48
                for k in QUESTIONS:
                    answers=[value(i,k) for i in pool]
                    want=target(k,order)
                    ok=answers.count(want)
                    if k in QUESTIONS[:3]:lowest=min(lowest,ok)
                    t["questions"].append(dict(**stamp,order=order,ask=k,n=len(pool),exact=ok,
                               other=answers.count(1-want),neither=answers.count(2),cut=answers.count(3),
                               later=answers.count(1-order)))
            later=sum(islast(i,k) for i in ids for k in ("owner","other"))
            both=sum(islast(i,"owner")and islast(i,"other")for i in ids)
            p=setcount(ident)
            whole=setcount(full)
            t["counts"].append(dict(**stamp,n=96,hello=totals[0],name=totals[1],pause=totals[2]if d else -1,
                    names_both=sum(good(i,"owner")and good(i,"other")for i in ids),
                    roles=sum(ident(i)for i in ids),positions=sum(good(i,"first")and good(i,"last")for i in ids),
                    later=later,both_later=both,minimum=lowest,people=p,whole=whole,
                    shortcut=int(4*later>=3*192 and 5*both>=3*96),
                    binding=int(p>=20 and 10*lowest>=9*48),conversation=int(whole>=18)))
    t["decisions"].append(dict(**tag0,**{k:int(all(q[k]for q in t["counts"]))for k in
                                             ("shortcut","binding","conversation")}))
    return t


def verify(t):
    sources={(p["seed"],p["arm"],p["step"]):p for source,name in
            (("education","shortexam"),("turntaking","extra"),("bluelift","shortexam"),("bluechat","shortexam"))
            for p in table(source,name)}
    key=lambda q:(q["seed"],q["arm"],q["step"])
    assert len(set(map(key,t["sources"])))==len(t["sources"])
    real=defaultdict(list)
    cases=deck()
    for v in t["sources"]:
        u=key(v)
        assert u[0]in (1,2,3)and u[1]in ARMS and v["deck"]==b.digest(cases)
        assert sources[u]["writer"]==v["writer"]and sources[u]["first"]==v["original"]
        assert v["ticks"]>0
        for name in ("first","again","writer","deck","input","tape","original","proof"):
            assert re.fullmatch("[a-f0-9]{64}",v[name])
        arms=[r for r in t["runs"]if key(r)==u]
        assert [v["stage"]for v in arms]==["exam","repeat"]
        assert all(float(a["elapsed"])>0 for a in arms)
        groups=[z for z in t["groups"]if key(z)==u]
        assert [r["batch"]for r in groups]==list(range(16))
        for g in groups:
            assert g["direct"]==g["before"]and g["interrupted"]==g["after"]
            assert g["direct"]!=g["interrupted"]
            assert all(re.fullmatch("[a-f0-9]{64}",g[k])for k in ("direct","interrupted","calls"))
        flags=[q for q in t["outcomes"]if key(q)==u]
        assert b.digest(flags)==v["flags"]
        for name,items in analyse(flags,tag(*u)).items():real[name]+=items
    for name,count in (("runs",2),("groups",16),("outcomes",1920)):
        assert len(t[name])==count*len(t["sources"])
    for name in FIELDS[4:]:assert t[name]==real[name],name


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t={k:list(table("swatchbook",k))for k in FIELDS}
    assert t["sources"]
    verify(t)
    print("SWATCHBOOK",len(t["sources"]),len(t["outcomes"]),t["decisions"])
