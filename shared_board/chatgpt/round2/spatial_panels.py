"""O1 reserved directions and corrections. Held pairs across all rephrasing."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import words,WORK,load_json
from spatial_book import (N,FIRST,LOC,SHAPES,TRAIN,EVAL,held,GRAMMAR,expand,ink,
                          CONTACT,STROKE,teacher)
from social_panels import text_id
from pen_lesson import PHRASES as ORIGINAL, sentence

SINGLE = ("Draw the {s} please.","Could you sketch the {s}?",
          "Please make the {s} for me.","Can you draw the {s} now?",
          "I would like you to sketch the {s}.","Paint the {s}, please.",
          "Put the {s} on the page.","Would you please draw the {s}?")
PAIR = ("Could you draw {x} {r} {y} please?","I want {x} {r} {y}, draw that.",
        "Please make {x} {r} {y} for me.","Draw {x} {r} {y} for me.",
        "Will you sketch {x} {r} {y}?","Can you put {x} {r} {y} for me?",
        "Would you paint {x} {r} {y} now?","Sketch {x} {r} {y} for me please.")
NAME = ("I would like {x} for the {k} shape.","My pick for the {k} shape is {x}.",
        "Let's have {x} as the {k} one.","For the {k} one please use {x}.",
        "I'd like my {k} shape to be {x}.","I picked {x} for my {k} one.")
FIX = ("Please change my {k} choice to {x}.","My {k} one should be {x} instead.",
       "I have changed my mind, use {x} for the {k} one.",
       "Actually, please make my {k} shape {x}.","For the {k} one I now want {x}.",
       "No, let's have {x} as the {k} shape.")
ASK = ("Would you draw the first one {r} the second one?",
       "Draw those with the first {r} the second.",
       "Please sketch the first {r} the second for me.",
       "Can you put the first shape {r} the second?",
       "I want the first {r} the second, draw them.",
       "Please put the first of them {r} the second.")
NOTE = ("Have you ever seen {x} {r} {y}?","We saw {x} {r} {y} today.",
        "I noticed {x} {r} {y}.","I have seen {x} {r} {y}.",
        "I could see {x} {r} {y}.","I just drew {x} {r} {y}.",
        "Look at {x} {r} {y}.","Do you like {x} {r} {y}?")
VARIED = (SINGLE,PAIR,NAME,FIX,ASK,NOTE)
PANELS = ("S","D","H","WD","WH","L","talk","note")
M = 160


def grammar_set(forms,held_out):
    one,two,name,change,ask,comment = forms[:6]
    def add(text):
        assert 1<=len(words(text))<=16,text
        result.add(text_id(text))
    result = set()
    for i in range(N):
        for pattern in one:
            add(pattern.format(s=SHAPES[i]) if held_out else expand(pattern,i))
        if not held_out:
            for pattern in forms[6]:
                add(expand(pattern,i))
        for pattern in name+change:
            for k in (0,1):
                add(expand(pattern,i,k=k))
        for j in range(N):
            for r in range(4):
                for pattern in two+comment:
                    add(expand(pattern,i,j,r))
    for pattern in ask:
        for r in range(4):
            add(expand(pattern,r=r))
    return result


def check(d):
    train = grammar_set(GRAMMAR,False)
    train.update(text_id(q) for q,a,f in d["ordinary"])
    train.update(text_id(sentence(t,i)) for t in ORIGINAL for i in range(7))
    test = grammar_set(VARIED,True)
    assert not (train&test),sorted(train&test)[:3]
    assert not held(*TRAIN.T).any() and held(*EVAL.T).all()
    a = np.repeat(np.arange(N),4)
    xy,calls = teacher(a,np.roll(a,6),np.arange(len(a))%4)
    assert np.abs(xy*48.+64.-63.5).max()<63.5
    assert (calls[:,:,:,1].sum(-1)==CONTACT).all()
    assert (np.linalg.norm(np.diff(xy,axis=2),axis=-1)*48).max()<4.
    return len(train),len(test)


def specification(d,p,seed,label,salt=140621,variant=VARIED):
    rng = np.random.default_rng([salt,seed,PANELS.index(label)])
    pick = lambda seq:seq[int(rng.integers(len(seq)))]
    fill = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    one,two,name,revise,ask,note = variant if label.startswith("W") or label in ("S","note") else GRAMMAR[:6]
    cases = []
    def row(idx,i,j,r,lines,alt=None):
        assert all(1<=len(words(q))<=16 for q in lines)
        if j>=0:
            assert held(i,j)
        return dict(i=i,j=j,r=r,lines=lines,start=idx,alternative=alt)
    if label=="S":
        for i in range(N):
            for t in range(64):
                prompt = one[t%len(one)]
                other = int((i+1+rng.integers(N-1))%N)
                cases.append(row(0,i,-1,0,[prompt.format(s=SHAPES[i])],prompt.format(s=SHAPES[other])))
    elif label=="talk":
        for s in rng.choice(fill,384,replace=len(fill)<384):
            cases.append(row(0,-1,-1,0,[str(s)]))
    elif label=="note":
        for i,j in EVAL.tolist():
            for r in range(4):
                for _ in range(4):
                    cases.append(row(0,i,j,r,[expand(pick(note),i,j,r)]))
    elif label in ("D","WD"):
        a,b = [],[]
        for i,j in EVAL.tolist():
            for axis in (0,2):
                for _ in range(4):
                    r = axis+int(rng.integers(2))
                    prompt = pick(two)
                    a.append(row(0,i,j,r,[expand(prompt,i,j,r)]))
                    b.append(row(0,i,j,r^1,[expand(prompt,i,j,r^1)]))
        cases = a+b
    elif label in ("H","WH","L"):
        a,b = [],[]
        for shared in range(N):
            for slot in (0,1):
                for r in range(4):
                    for _ in range(2):
                        old = int((shared+rng.integers(2,N-1))%N)
                        assert not held(old,shared)
                        pair = [shared]*2
                        pair[slot] = old
                        order = rng.permutation(2)
                        opening = [expand(pick(name),pair[k],k=k) for k in order]
                        edit,end = pick(revise),expand(pick(ask),r=r)
                        extra = [str(t) for t in rng.choice(fill,24)] if label=="L" else []
                        switch = 1 if rng.integers(2) else -1
                        for rows,step in ((a,switch),(b,-switch)):
                            value = (shared+step)%N
                            pair[slot] = value
                            lines = opening+[expand(edit,value,k=slot)]+extra+[end]
                            rows.append(row(0,*pair,r,lines))
        cases = a+b
    else:
        raise ValueError(label)
    if label in ("D","WD","H","WH","L"):
        assert len(cases)==2*M
        start = rng.uniform(0.,127.,(M,2)).tolist()
        for x,y,pos in zip(a,b,start):
            x["start"],y["start"] = pos,pos
            changes = [j for j,(s,t) in enumerate(zip(x["lines"],y["lines"])) if s!=t]
            if label.endswith("D"):
                assert changes==[0] and x["r"]^1==y["r"] and (x["i"],x["j"])==(y["i"],y["j"])
            else:
                assert changes==[2] and x["r"]==y["r"] and (x["i"]!=y["i"])^(x["j"]!=y["j"])
                left,right = words(x["lines"][2]),words(y["lines"][2])
                assert len(left)==len(right) and sum(p!=q for p,q in zip(left,right))==1
        from collections import Counter
        settings = Counter((x["i"],x["j"],x["r"]) for x in cases)
        assert len(settings)==80 and set(settings.values())=={4}
    else:
        for x,position in zip(cases,rng.uniform(0.,127.,(len(cases),2)).tolist()):
            x["start"] = position
    marker = hashlib.blake2b(json.dumps(cases,sort_keys=True).encode(),digest_size=12).hexdigest()
    return cases,marker


if __name__=="__main__":
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    print(check(d))
    for s in (1,2,3):
        for k in PANELS:
            trial,key = specification(d,p,s,k)
            print(s,k,len(trial),key)
