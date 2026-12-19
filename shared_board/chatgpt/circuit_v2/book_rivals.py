"""RIVAL paired practice. Only this writer sees both histories together.

The six aligned files share one alphabet. Parts 0 through 2 hold *ordinary*
training conversations. Parts 3 through 5 contain a competing token at the
first disagreement in the final reply, and zero elsewhere. They are valid
only in the loss path. Ordinary replay visits have no competing token.
"""
from collections import Counter
from itertools import chain
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_salon import accept
from book_cast import (invent,REMEMBER,BRIDGES,ROLES,LOC,ITEMS,NAMES,practice,
                       ROOT,signature,reserved,Tokenizer)
from books_data import save,encode_batch,ANSWER,BOT,END
from book_supplement import public,activate
from book_shelves import load

SALT=79177117
COLOURS="brown orange black white green grey blue yellow violet gold red purple pink silver".split()
PLURAL=("cakes boats hats stars shells flags pens flowers coins buttons photos sweets tickets gloves marbles "
        "bananas stamps beans oranges lemons tokens jars cherries grapes stones balls cookies bags boxes").split()
FIGURES="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
RANGE=["Number only.","Just the answer.","Reply with a number.","Tell me the total.","Just say how many.",
       "A quick answer will do.","I only want the number.","I need one number.",""]
BRIEF=["","One word.","Nothing else.","Keep it short.","Give the name alone.","Just tell me their name.","Name only, please."]


def person(r):
    return invent(r) if r.randrange(4) else r.choice(NAMES)


def names(r):
    a=b=person(r)
    while b==a:
        b=person(r)
    return a,b


def pair(r,kind):
    """A changed operand, argument, goal or earlier event changes the last reply."""
    pick=r.choice
    a,b=names(r)
    p,q=r.sample(PLURAL,2)
    x,y=r.sample(COLOURS,2)
    ob=pick(ITEMS)
    begin=pick(["","", "","Hey. ","Please help me. ","A quick question. ","Let's try this. "])
    u,v=r.sample(ROLES,2)
    final=pick(["",".","."])
    replies=pick(REMEMBER)
    brief=pick(BRIEF)
    distract=pick(BRIDGES)
    shape=r.choices(["single","multi","detour"],[55,31,14])[0]
    if kind in ("sum","balance","give"):
        n=r.randint(2,13)
        m=r.randint(1,min(7,n,20-n))
        start=pick([f"{a} has {n} {p}.",f"{a} starts with {n} {p}.",
                    f"There are {n} {p} in a bag that belongs to {a}.",
                    f"At first {a} had {n} {p}.",f"{a} brought {n} {p}."])
        if kind=="give":
            k=r.randint(m,20-m)
            other=pick([f"{b} has {k} {p}.",f"{b} has another {k} {p}.",f"{b} starts with {k} {p}."])
            start=start+" "+other if r.random()<.72 else f"{b} has {k} {p}. "+start
            change=pick(["{A} gives {B} {m} of them.","{A} hands {m} of the {p} to {B}.",
                         "{B} gets {m} {p} from {A}.","{A} passes {m} over to {B}."])
            steps=[change.format(A=j,B=l,m=m,p=p) for j,l in [(a,b),(b,a)]]
            if r.randrange(2):
                who=a
                values=[n-m,n+m]
            else:
                who=b
                values=[k+m,k-m]
        elif kind=="balance":
            who=a
            if r.random()<.5:
                start+=f" {b} has {r.randint(1,16)} {q}. We are counting the {p}."
            steps=[pick([f"{a} loses {m}.",f"{a} gives away {m}.",f"Then {a} sells {m} of them.",
                         f"{a} leaves {m} behind.",f"{a} takes {m} out and gives them to {b}."]),
                   pick([f"{a} finds {m} more.",f"{a} gets another {m}.",f"{b} sends {a} {m} more.",
                         f"{a} buys {m} more.",f"Then {a} collects {m} more."])]
            values=[n-m,n+m]
        else:
            who=a
            factors=r.sample(range(1,min(8,20-n)+1),2)
            inc=r.choice([1,-1]) if n>=max(factors) else 1
            fmt=pick(["{a} adds {m} more.","{a} receives {m} new ones.","Then {a} finds {m} more {p}."] if inc>0 else
                     ["{a} sells {m} of them.","Then {a} gives away {m} {p}.","Subtract {m} from that."])
            steps=[fmt.format(a=a,m=j,p=p) for j in factors]
            values=[n+inc*j for j in factors]
        ask=pick([f"How many {p} does {who} have now?",f"How many are left with {who}?",
                  f"How many {p} belong to {who} in the end?",f"Now how many does {who} have?",
                  f"What's the new total for {who}?",f"Count {who}'s {p}."])
        if r.random()<.11:
            answers=[FIGURES[j].capitalize()+final for j in values]
            ask+=" In words."
        else:
            answers=[str(j)+final for j in values]
            ask=(ask+" "+pick(RANGE)).strip()
        opening=[start,start]
        questions=[f"{s} {ask}" for s in steps]
    elif kind=="earlier":
        t=pick(["{j} arrives before {k}.","{k} arrives after {j}.","First came {j}, then {k}.",
                "{j} came in earlier than {k}.","{k} was the last to arrive. {j} was already there.",
                "Of {k} and {j}, {j} got there first."])
        opening=[t.format(j=j,k=k) for j,k in [(a,b),(b,a)]]
        earlier=r.randrange(2)
        query=pick(["Who got there first?","Who was earlier?","Who was the first to arrive?"] if earlier else
                   ["Who came later?","Who arrived last?","Which one arrived second?"])
        questions=[(query+" "+brief).strip()]*2
        answers=[j+final for j in ([a,b] if earlier else [b,a])]
    elif kind in ("owner","role"):
        t=pick(["The {u} is {j}. The {v} is {k}.","We call the {u} {j} and the {v} {k}.",
                "I named the {v} {k}, and the {u} is called {j}.","{j} is my {u}. {k} is my {v}.",
                "{k} is the name of the {v}. {j} is the name of the {u}."] if kind=="role" else
               ["{j} has the {u}. {k} has the {v}.","The {v} belongs to {k}, and the {u} belongs to {j}.",
                "{k} owns the {v}, while {j} owns the {u}.","I gave the {u} to {j} and the {v} to {k}."])
        if kind=="owner":
            u,v=r.sample(ITEMS,2)
        opening=[t.format(j=j,k=k,u=u,v=v) for j,k in [(a,b),(b,a)]]
        subject=pick([u,v])
        query=pick([f"What do I call the {subject}?",f"What's the {subject}'s name?",f"Name the {subject}."] if kind=="role" else
                   [f"Who owns the {subject}?",f"Whose {subject} is it?",f"Who has the {subject}?"])
        questions=[(query+" "+brief).strip()]*2
        answers=[j+final for j in ([a,b] if subject==u else [b,a])]
    elif kind=="edit":
        opening=[pick([f"The {ob} is {x}.",f"Make a note. The {ob} is {x}.",f"Remember my {x} {ob}."])]*2
        ask=pick([f"What colour is the {ob} now?",f"Which colour should I use for the {ob}?",
                  "What colour is it in the end?"])+" "+pick(["One word.","Colour only.","Nothing else."])
        questions=[s+" "+ask for s in
                   [pick([f"Correction. It's {y} now.",f"I was mistaken. It's {y}.",f"Change it to {y}."]),
                    pick([f"What if it was {y}? That's a thought only.",f"I thought about {y}. Keep it as it is.",
                          f"Ignore the suggestion to make it {y}."])]]
        answers=[j.capitalize()+final for j in [y,x]]
    elif kind=="signal":
        site,place=r.sample(LOC,2)
        opening=[pick([f"For {x}, go to the {site}. For {y}, go to the {place}.",
                       f"If the flag is {y} choose the {place}, and if it is {x} choose the {site}.",
                       f"The {site} has a {x} sign. The {place} has a {y} sign."])]*2
        t=pick(["Which place goes with {c}?","Where should I go for {c}?","Pick the place for {c}."])
        questions=[t.format(c=j)+" Just the place." for j in [x,y]]
        answers=[j.capitalize()+final for j in [site,place]]
    else:
        assert kind=="intent"
        site=pick(LOC)
        opening=[pick([f"My character is {a}. The story is set near the {site}.",
                       f"I have an idea for a story about {a} and a {x} {ob} by the {site}."])]*2
        shape="multi"
        questions=[pick(["Write me the opening now.","Give me the first two sentences.","Go on and write the beginning."]),
                   pick(["Wait a moment before writing.","Don't start writing yet.","Let's leave it for later."])]
        answers=[pick([f"{a} was alone by the {site}. Was that a {x} {ob} under the tree?",
                       f"The {x} {ob} was gone. {a} hurried back to the {site}.",
                       f"On the way to the {site}, {a} heard a noise. Someone was following close behind."]),
                 pick(["I'll wait.","Of course. I'll wait.","All right.","Sure. I'll hold off."])]
    out=[]
    for j in r.sample([0,1],2):
        lead=begin+opening[j]
        if shape=="single":
            flat=[lead+" "+questions[j],answers[j]]
        else:
            flat=[lead,replies]+(list(distract) if shape=="detour" else [])+[questions[j],answers[j]]
        out.append([("assistant" if i%2 else "user",s) for i,s in enumerate(flat)])
    return out


def groups(r,stats,prior):
    check=accept()
    known=set().union(*(reserved(k)[0] for k in ("chat","lessons","fiction")))
    def allowed(v):
        return check(v) and signature(v) not in known
    while True:
        chunk=[]
        for _ in range(7):
            kind=r.choices(["sum","balance","give","earlier","owner","role","edit","signal","intent"],
                           [12,16,21,9,9,9,9,7,8])[0]
            while True:
                a,b=pair(r,kind)
                if allowed(a) and allowed(b) and a[-1]!=b[-1]:
                    known.update([signature(a),signature(b)])
                    chunk.append((a,b))
                    stats[kind]+=2
                    break
                stats["excluded"]+=2
        while len(chunk)<13:
            _,v=next(prior)
            if allowed(v):
                known.add(signature(v))
                chunk.append((v,))
                stats["replay"]+=1
            else:
                stats["excluded"]+=1
        r.shuffle(chunk)
        yield chunk


def tagged(codec,chunk):
    visits=list(chain.from_iterable(chunk))
    enc=iter(encode_batch(codec,visits))
    for group in chunk:
        docs=[next(enc) for _ in group]
        tags=[[0]*len(s) for s in docs]
        if len(group)==2:
            a,b=group
            assert a[-1][0]==b[-1][0]=="assistant" and a[-1]!=b[-1] and a!=b
            assert a[1:-1:2]==b[1:-1:2] and a[::2]!=b[::2]
            i,j=(len(s)-s[::-1].index(BOT) for s in docs)
            for k,(p,q) in enumerate(zip(docs[0][i:],docs[1][j:])):
                assert p&ANSWER and q&ANSWER
                if p!=q:
                    tags[0][i+k]=q-ANSWER
                    tags[1][j+k]=p-ANSWER
                    break
            else:
                raise ValueError("identical replies")
        for v,d,t in zip(group,docs,tags,strict=True):
            assert d[-1]==END+ANSWER and sum(bool(k) for k in t)==len(group)-1
            yield v,d,t


def create(codec,limit=8000000):
    r=Random(SALT)
    stats=Counter()
    stream=groups(r,stats,practice(Random(SALT+1)))
    for i in range(3):
        begin=stats.copy()
        paths=[ROOT/f"rivals_{i+offset:03d}.u16" for offset in [0,3]]
        if any(p.exists() or p.with_suffix(".json").exists() for p in paths):
            raise FileExistsError("new data only")
        n=docs=total=reply=marks=0
        with paths[0].with_suffix(".wip").open("xb") as body, paths[1].with_suffix(".wip").open("xb") as foil:
            while n<limit:
                chunk=list(chain.from_iterable(next(stream) for _ in range(8)))
                for visit,tokens,tags in tagged(codec,chunk):
                    np.asarray(tokens,dtype="<u2").tofile(body)
                    np.asarray(tags,dtype="<u2").tofile(foil)
                    n+=len(tokens)
                    marks+=sum(bool(q) for q in tags)
                    docs+=1
                    for who,s in visit:
                        total+=len(s.encode())
                        reply+=(who=="assistant")*len(s.encode())
        assert 10*marks==7*docs
        for k,p in enumerate(paths):
            raw=p.with_suffix(".wip")
            meta=dict(name=p.stem,tokens=n,bytes=total if not k else 0,answer_bytes=reply if not k else 0,
                      documents=docs,alphabet=public.fingerprint(ROOT/"alphabet.json"),sha256=public.fingerprint(raw),
                      stats=dict(stats-begin,labels=k,marked=marks))
            raw.rename(p)
            save(p.with_suffix(".json"),meta)
            print(p.name,n,docs,marks,meta["sha256"],flush=True)


if __name__=="__main__":
    load()
    activate()
    create(Tokenizer.from_file(str(ROOT/"alphabet.json")))
