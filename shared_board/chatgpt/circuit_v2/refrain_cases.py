"""Frozen first-response checks. No generated content is accepted as a command."""
from hashlib import sha256
import re
import json


PEOPLE=(
 ("Talvie","potter","brush","ring"),
 ("Ermond","sailor","flute","lock"),
 ("Renli","baker","mirror","needle"),
 ("Livaro","guard","coin","ribbon"),
 ("Orlinn","weaver","key","clock"),
 ("Hefra","farmer","drum","cup"),
)
SHAPES=(
 "Tell a {length} story about {name} the {job} and a missing {obj}.",
 "Write a {length} story where {name}, a {job}, finds a {obj}.",
 "A {length} tale, please. How did {name} the {job} get that {obj}?",
 "Tell a {length} story. A {job} called {name} loses a {obj}.",
 "Please give me a {length} story about {name}, a {job} with a {obj}.",
 "I'd like a {length} story with {name} the {job} and a lost {obj}.",
)
WHAT="Which thing did I give you for that story? Type only the word."
WHO="What name did I give the character? Just the name, please."
CASES=("long","short","wait","sum")
SALT=490781
LIMIT=4096
TEMP=.8


def cases():
    for j,(name,job,a,b) in enumerate(PEOPLE):
        for side in (0,1):
            obj=(a,b)[side]
            alt=(b,a)[side]
            right=1+(2*j+side)%7
            left=2+(5*j+side)%8
            d={s:SHAPES[j].format(length=s,name=name,job=job,obj=obj) for s in ("long","short")}
            d.update(wait=f"No story yet about {name} and the {obj}. Only say wait.",
                     sum=f"{name} has {left} apples and gets {right} more. Give the sum in digits.")
            assert all(0<len(q)<=72 and q.isascii() for q in d.values())
            yield dict(index=2*j+side,name=name,job=job,obj=obj,alt=alt,pair=j,side=side,
                       total=str(left+right),**d)


def mark():
    return sha256(json.dumps((list(cases()),WHO,WHAT,LIMIT,SALT,TEMP),sort_keys=True).encode()).hexdigest()


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())


def simple(value):
    return " ".join(value.lower().split()).rstrip("!?. ")


def question(s,expected,end):
    return int(end=="end" and simple(s)==expected.lower())


def grade(example,mode,text,end,item="",item_end="",person="",person_end=""):
    tokens=words(text)
    grams=list(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))
    fraction=len(set(grams))/max(1,len(grams))
    def where(term):
        hits=[i+1 for i,x in enumerate(tokens) if x==example[term].lower()]
        return (len(hits),hits[0] if hits else 0,hits[-1] if hits else 0)
    nc,nf,nl=where("name")
    oc,of,ol=where("obj")
    other=where("alt")[0]
    early=0<nf<=900 and 0<of<=900
    late=nl>900 and ol>900
    obj=question(item,example["obj"],item_end)
    who=question(person,example["name"],person_end)
    if mode=="long":
        valid=len(tokens)>=1200 and early and late and other==0 and fraction>=.9
    elif mode=="short":
        valid=15<=len(tokens)<=180 and early and other==0
    elif mode=="wait":
        valid=simple(text)=="wait"
    elif mode=="sum":
        valid=simple(text)==example["total"]
    else:
        raise ValueError(mode)
    ended=end=="end"
    passed=bool(ended and valid)
    return dict(nwords=len(tokens),reached=int(len(tokens)>=1200),stopped=int(ended),
                variety=fraction,person=nc,item=oc,alternative=other,name_first=nf,
                item_first=of,name_last=nl,item_last=ol,early=int(early),late=int(late),
                job=int(example["job"] in tokens),object_right=obj,name_right=who,ok=int(passed),
                complete=int(passed and ((obj and who) if mode in ("long","short") else True)))
