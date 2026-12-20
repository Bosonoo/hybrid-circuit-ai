"""Pack the identical QUARTERS histories and four additional ordinary turns.

All demonstrations here are synthetic. Targets are separate arrays. Only past
and current owner symbols are permitted in the sensory and associative paths.
"""
from pathlib import Path
import sys
import json
import random
import re
from collections import Counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature,digest,store
import quarters_cases as q
from weft_cell import N,P

REGULAR=4
TURN=4
B=q.BATCH+REGULAR
LENGTH=q.TICKS+1
NEUTRAL=(
    "Please write a short story about {name} the {job} and the lost {object}.",
    "What happens when {name}, a {job}, loses the {object}? Make up a very long story.",
    "Can we just talk? I had a hard week and I want a friendly ear.",
    "Say hello. I have a question about painting.",
    "Can you find a rhyme for {object}?",
    "I'd like to see a picture with a {object} and a {job}.",
    "Who gives the {object} away if {name} hands it to {second}?",
    "What if {name} gave the {object} to {second}? Don't change anything.",
    "What's {x} plus {y}? Give only the number.",
    "There are {x} pens in a drawer and {y} more in a bag. How many altogether?",
    "Which do you like better, the morning or the evening?",
    "Tell me about a {job}. What does a {job} do?",
    "What was the day of the week before yesterday?",
    "Please explain the difference between a name and an occupation.",
    "Please wait until I decide. Just say wait.",
    "If you don't know the answer, tell me so.",
    "Could you add the numbers {y} and {x} and write the total?",
    "Where do we begin? I'm stuck.",
    "Don't draw anything. What colour would you use?",
    "Let's start again. Can you remember everything we talked about?",
    "What should I call a new friend?",
    "What is your name?",
    "Who are you?",
    "What can you help me with?",
)


def course(seed):
    values,_=q.lists()
    r=random.Random(381113+seed)
    u=random.Random(550153+seed)
    for j in range(q.STEPS):
        for _ in range(q.BATCH):
            d=q.scene(r,values,r.randrange(3*32),False)
            x=q.render(d,r.choice(q.BRANCHES))
            teaches=[tuple(d["actual"].values()),(),(),()]
            if x["branch"] in ("change","unrelated"):
                teaches[1+int(x["delay"]<2)]=(d["change"],)
            yield x,teaches
        for _ in range(REGULAR):
            text=u.choice(NEUTRAL).format(x=u.randint(0,87),y=u.randint(0,21),
                second=u.choice(values["name"]),**{k:u.choice(v) for k,v in values.items()})
            yield dict(before=(),ask=text,truth=""),[(),(),(),()]


def fields(codec,row):
    parts=(*row["before"],row["ask"])
    seq=[0]
    index=np.zeros((TURN,N+1),np.int32)
    encs=[None]*(TURN-len(parts))
    for col,text in enumerate(parts,len(encs)):
        enc=codec.encode(text)
        assert codec.decode(enc.ids)==text
        symbols=[i+8 for i in enc.ids]
        seq.append(1)
        offset=len(seq)
        seq.extend(symbols)
        final=len(seq)
        seq.append(3)
        index[col,-1]=final
        sampled=np.arange(max(offset,final-N),final)
        assert sampled.size>0
        index[col,N-sampled.size:N]=sampled
        encs.append(enc)
    assert len(seq)<=LENGTH
    return seq,index,encs


def labels(codec,row,teaches,encs):
    marks=np.zeros((TURN,N),np.uint8)
    correct=np.zeros(P,np.int32)
    found=[]
    for j,(enc,words) in enumerate(zip(encs,teaches,strict=True)):
        if enc is None:
            assert not words
            continue
        text=codec.decode(enc.ids)
        for name in words:
            matches=list(re.finditer(r"\b"+re.escape(name)+r"\b",text))
            assert len(matches)==1,(j,len(matches))
            m=matches[0]
            index=[i for i,(a,b) in enumerate(enc.offsets) if b>m.start() and a<m.end()]
            vals=[enc.ids[i]+8 for i in index]
            assert len(index)<P and codec.decode([k-8 for k in vals]).strip()==name
            pos=N-len(enc.ids)+index[0]
            assert pos>=0 and not marks[j,pos]
            marks[j,pos]=1
            if name==row["truth"]:
                found.append(vals)
    if row["truth"]:
        assert len(found)==1 and len(found[0])<P
        correct[:len(found[0])+1]=found[0]+[3]
    return marks,correct


def prepare(root,seed):
    folder=root/("v2weftdata"+str(seed))
    folder.mkdir(exist_ok=True)
    inputs=q.alphabet(root)
    parent=root/("v2quartersdata"+str(seed))
    check=json.loads((parent/"settings.json").read_bytes())
    n=q.STEPS*B
    x=np.zeros((n,LENGTH),np.int32)
    pos=np.zeros((n,TURN,N+1),np.int32)
    pairs=np.zeros((n,TURN,N),np.uint8)
    answers=np.zeros((n,P),np.int32)
    requests=[]
    factual=[]
    for i,(row,t) in enumerate(course(seed)):
        seq,idx,enc=fields(inputs,row)
        marks,truth=labels(inputs,row,t,enc)
        x[i,:len(seq)]=seq
        pos[i]=idx
        pairs[i]=marks
        answers[i]=truth
        if row["truth"]:
            factual.append(row)
        else:
            requests.append(row["ask"])
    assert signature(factual)==check["course"] and check["test"]==q.exam()
    assert not set(requests)&{s["ask"] for s in q.held()}
    src=dict(x=x,pos=pos,pairs=pairs,target=answers)
    info=dict(seed=seed,engine=digest(Path(__file__)),parent=check["course"],
              neutral=signature(requests),neutral_unique=len(set(requests)),truths=len(factual),
              cases=n,stream=check["sha256"],held=q.exam(),alphabet=check["alphabet"],
              batch=B,base=q.BATCH,turns=TURN,capacity=N,steps=q.STEPS,
              targets=int((answers!=0).sum()),changes=int(pairs.sum()))
    hashfiles={}
    for k,v in src.items():
        p=folder/(k+".npy")
        if p.exists():
            assert np.array_equal(np.load(p,allow_pickle=False),v)
        else:
            with p.open("xb") as w:
                np.save(w,v,allow_pickle=False)
        hashfiles[k]=digest(p)
    info["hashes"]=hashfiles
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==info
    else:
        store(p,info)
    print(seed,signature(info),info["changes"],info["targets"],info["neutral_unique"],flush=True)


if __name__=="__main__":
    for i in (1,2,3):
        prepare(Path(sys.argv[1]),i)
