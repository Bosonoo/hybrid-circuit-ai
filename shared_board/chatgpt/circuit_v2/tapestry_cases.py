"""TAPESTRY. Three meanings rotate through the very same spellings."""
from pathlib import Path
from collections import Counter
from itertools import product
import argparse
import json
import sys
import random
import re

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,signature,store,atomic
import quarters_cases as q
import weftr_exam as revised
from weftr_cases import course,fields,labels,B,TURN,N
from weft_cell import WORDS

INTRO=(
    "I'm sketching a {job} who keeps a {object}. Their name is {name}.",
    "The name in my notes is {name}. The job is {job} and they found a {object}.",
    "In the draft I gave a {object} to {name}, who is a {job}.",
    "Our {job}, a person named {name}, is carrying a {object}.",
    "I have a {object} and a character called {name}. They work as a {job}.",
    "My character is {name}. The item they carry is a {object}. Their job is {job}.")
ALTER={
   "change":("A revision for you. Change the {key} to {value} for real.",
      "I've made up my mind about the {key}. Use {value} instead.",
      "Please set the {key} to {value} now. This is final.",
      "Make this edit. The new {key} will be {value}."),
   "imagined":("Just imagine that the {key} was {value} instead.",
      "In a different world the {key} would be {value}.",
      "Suppose we imagined {value} for the {key}.",
      "Picture the {key} as {value}, purely as a possibility."),
   "discussion":("We spoke about {value} for the {key}. Keep what we had.",
      "I considered a new {key} of {value}, but keep the old one.",
      "What about {value} for the {key}? Don't change my draft.",
      "My friend suggested {value} as the {key}. I said no.")}
NEUTRAL=(
    "It got colder while we were outside, so I went home for a sweater.",
    "I had to move the chairs and clear a space so we could sit down.",
    "There's some rain coming. I can see it over the hills to the east.",
    "The lights went out a little past midnight. I was still awake.")
QUES={
   "name":("Give only the character's current name.","What name does the person have now?",
           "Which name did I finally use? One word.","Remind me of the name in this draft."),
   "job":("Which job does my character have now?","Tell me just the job in my notes.",
          "What occupation are we using? One word.","Give only the chosen profession."),
   "object":("Which object is in my notes now?","Tell me the item they're carrying. One word.",
             "What object do they have at this point?","Give me only the item in my draft.")}


def lexicon():
    # Across the three rotations each initial string has all three roles.
    r=random.Random(492517)
    names=["".join(z) for z in product("vznmf","aoeu","ndrl","ie","zvt","on")]
    r.shuffle(names)
    return names[:64]


def held():
    pool=lexicon()
    for group in range(16):
        base=pool[4*group:4*group+3]
        alternative=pool[4*group+3]
        for rotation in range(3):
            values=dict(zip(q.KEYS,base[rotation:]+base[:rotation],strict=True))
            idx=(rotation+group)%3
            key=q.KEYS[idx]
            other=q.KEYS[(idx+1+group%2)%3]
            lead=INTRO[group%6].format(**values)
            filler=NEUTRAL[(group//4+rotation)%4]
            delay=2*((group//2+rotation)%2)
            for b in q.BRANCHES:
                kind=b if b!="unrelated" else "change"
                txt=ALTER[kind][group%4].format(key=key,value=alternative)
                ask=other if b=="unrelated" else key
                truth=alternative if b=="change" else values[ask]
                before=(lead,txt,filler) if delay else (lead,filler,txt)
                yield dict(before=before,ask=QUES[ask][group//4],main=key,read=ask,truth=truth,
                           delay=delay,alternative=alternative,old=values[ask],branch=b)


def seal():
    rows=list(held())
    assert len(rows)==192 and len(set(lexicon()))==64
    assert len(set((*r["before"],r["ask"]) for r in rows))==192
    assert all(rows[j]["before"]==rows[j+3]["before"] for j in range(0,192,4))
    assert all(sum(x["read"]==k for x in rows)==64 for k in q.KEYS)
    other={w.lower() for h in (*q.held(),*revised.held()) for s in (*h["before"],h["ask"]) for w in re.findall("[a-zA-Z]+",s)}
    assert not other.intersection(lexicon())
    return signature(rows)


def target(codec,row,teaches,encs):
    # Positions refer to the 48-contact tail. This tensor is loss-only.
    y=np.full((TURN,WORDS),N,dtype=np.int32)
    if not row["truth"]:
        return y,-1
    for step,enc in enumerate(encs):
        text=codec.decode(enc.ids)
        for j,value in enumerate(teaches[step]):
            role=j if not step else q.KEYS.index(row["main"])
            m,=list(re.finditer(r"\b"+re.escape(value)+r"\b",text))
            start=next(i for i,(lo,hi) in enumerate(enc.offsets) if hi>m.start() and lo<m.end())
            y[step,role]=N-len(enc.ids)+start
    assert len(set(y[0]))==4 and 0<=y.min() and y.max()==N
    return y,q.KEYS.index(row["read"])


def make(root,seed):
    codec=q.alphabet(root)
    folder=root/("v2tapestrydata"+str(seed))
    folder.mkdir(exist_ok=True)
    prev=root/("v2weftrdata"+str(seed))
    info=json.loads((prev/"settings.json").read_bytes())
    arrays={}
    for k,v in info["hashes"].items():
        p=prev/(k+".npy")
        assert digest(p)==v
        arrays[k]=np.load(p,allow_pickle=False)
    total=B*q.STEPS
    rows=np.zeros((total,TURN,WORDS),dtype=np.int32)
    keys=np.zeros(total,dtype=np.int32)
    ban=set(lexicon())
    probes=list(held())
    forbidden={s for x in probes for s in (*x["before"],x["ask"])}
    maximum=0
    for i,(row,t) in enumerate(course(seed)):
        for txt in (*row["before"],row["ask"]):
            assert txt not in forbidden and not ban.intersection(re.findall("[a-z]+",txt.lower()))
        seq,pos,encs=fields(codec,row)
        mask,truth=labels(codec,row,t,encs)
        y,k=target(codec,row,t,encs)
        rows[i],keys[i]=y,k
        assert np.array_equal(pos,arrays["pos"][i])
        assert np.array_equal(mask,arrays["pairs"][i])
        assert np.array_equal(truth,arrays["target"][i])
        assert np.array_equal(seq,arrays["x"][i,:len(seq)]) and not arrays["x"][i,len(seq):].any()
        valid=np.where(y<N)
        assert len(valid[0])==mask.sum() and mask[valid[0],y[valid]].all()
    assert i+1==total and (keys<0).sum()==4800
    for row in probes:
        seq,idx,enc=fields(codec,row)
        maximum=max(maximum,max(len(e.ids) for e in enc))
        assert maximum<=N
        assert len(codec.encode(" "+row["truth"]).ids)<12
    paths={}
    for name,u in (("positions",rows),("query",keys)):
        f=folder/(name+".npy")
        if not f.exists():
            def save(p):
                with p.open("xb") as file:
                    np.save(file,u,allow_pickle=False)
            atomic(f,save)
        assert np.array_equal(u,np.load(f,allow_pickle=False))
        paths[name]=digest(f)
    doc=dict(parent=signature(info),engine=digest(Path(__file__)),seed=seed,
             study=seal(),active=int((rows<N).sum()),idle=int((keys<0).sum()),hashes=paths,
             peak=maximum,questions=[int((keys==j).sum()) for j in range(3)])
    stored=folder/"settings.json"
    if stored.exists():
        assert json.loads(stored.read_bytes())==doc
    else:
        store(stored,doc)
    print(seed,signature(doc),doc["active"],doc["questions"],maximum,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(seal(),flush=True)
    for i in (1,2,3):
        make(a.root,i)
