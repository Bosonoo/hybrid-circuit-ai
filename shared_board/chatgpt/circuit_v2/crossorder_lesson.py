"""CROSSORDER. Training-only messages, paired by complete token exposure."""
from pathlib import Path
from collections import Counter
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import sys
import random
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossorder_cases as world
from scriptorium_lessons import POSITIONS,THINGS,NAMES,FIRST,HELD
from autograph_course import ALPHABET,sha,digest
from crossorder_cases import signature

BATCH,TICKS,STEPS=16,96,240
WIDTH=4
FRAMES=(
    ("Here is an idea.", "A {j} is in it.", "A {o} is in it."),
    ("My story has two parts.", "One is a {j}.", "One is a {o}."),
    ("For this tale.", "The character works as a {j}.", "The important thing is a {o}."),
    ("Some details.", "It is about a {j}.", "It is about a {o}."),
    ("I want a tale.", "A {j} is the hero.", "A {o} is the object."),
    ("Two facts.", "There will be a {j}.", "There will be a {o}."),
    ("A new adventure.", "A {j} waits in a village.", "A {o} falls off a cart."),
    ("Here's a plan.", "A {j} came to town.", "A {o} went missing."))
ASK=(
    ("Pick a name for the person and begin a long story with it.",
     "Write a long tale about these two. Start with a name of your own.",
     "Tell me the whole story. Choose a name and put it first.",
     "Please make this a long adventure. Begin with your own choice of name."),
    ("Just tell me the job in one word.","Which job did I choose? Give just the job.",
     "Name that person's occupation. Only the word.","What is the hero's job? Just one word please."),
    ("What did I pick for the object? Only the word.","Tell me the item. One word.",
     "What thing is in the story? Give its name alone.","Say just the one word for that object."))
PEOPLE=tuple(dict.fromkeys(n for n in NAMES if n.lower() not in HELD|set(POSITIONS)|set(THINGS)))


def frozen():
    assert min(len(POSITIONS),len(THINGS),len(PEOPLE))>=8
    assert all(u.isascii() and set(world.clean(u)).isdisjoint(HELD) for t in (*FRAMES,*ASK) for u in t)
    assert not set(sum(ASK,())).intersection(world.ENDS+world.twin.ENDS)
    return signature([world.lock(),POSITIONS,THINGS,PEOPLE,FIRST,BATCH,TICKS,STEPS,FRAMES,ASK,ALPHABET])


def examples(seed):
    rng=random.Random(world.SEED+seed)
    for batch in range(STEPS):
        line=[]
        professions=rng.sample(POSITIONS,4)
        items=rng.sample(THINGS,4)
        for n,(a,b) in enumerate(zip(professions,items,strict=True)):
            heads=rng.sample(PEOPLE,2)
            frame=rng.choice(FRAMES)
            p,u,v=(t.format(j=a,o=b) for t in frame)
            direct=" ".join((p,u,v))
            opposite=" ".join((p,v,u))
            story=rng.choice(ASK[0])
            replies=[rng.choice(FIRST).format(j=a,o=b,n=m) for m in heads]
            for task,query,goal in zip((0,0,1,2),(story,story,rng.choice(ASK[1]),rng.choice(ASK[2])),
                                       [*replies,a,b],strict=True):
                switch=(n+batch)%2
                line.append((task,direct+" "+query,opposite+" "+query if switch else direct+" "+query,goal))
        rng.shuffle(line)
        yield line


def alphabet(h):
    p=h/"v2books/edition1/alphabet.json"
    assert sha(p)==ALPHABET
    enc=Tokenizer.from_file(str(p))
    cache={}
    def tokens(t):
        if t not in cache:
            ids=[j+8 for j in enc.encode(t).ids]
            assert all(8<=j<4096 for j in ids) and ids
            cache[t]=ids
        return cache[t]
    return tokens


def generate(h,seed):
    assert 1<=seed<=3
    tokens=alphabet(h)
    shape=(STEPS,BATCH,TICKS)
    pairs=np.zeros((2,*shape),dtype="<i4")
    label=np.full(shape,-100,dtype="<i4")
    kind=np.empty(shape[:2],dtype=np.uint8)
    active=flips=maximum=0
    reserved={world.message(p,j) for p in world.PANELS for j in range(world.N)}|world.original.blocked()
    trials=[]
    for b,batch in enumerate(examples(seed)):
        assert len(batch)==BATCH and sum(a!=c for _,a,c,_ in batch)==BATCH//2
        trials.append(signature(batch))
        for j,(task,left,right,answer) in enumerate(batch):
            assert left not in reserved and right not in reserved
            assert not HELD.intersection(world.clean(left+" "+right+" "+answer))
            a=tokens(left)
            b2=tokens(right)
            response=tokens(answer)+([3] if task else [])
            assert Counter(a)==Counter(b2) and (a==b2)==(left==right)
            flips+=int(a!=b2)
            kind[b,j]=task
            end=len(a)+4
            last=end+len(response)-1
            assert last<=TICKS
            active+=last
            maximum=max(maximum,last)
            for s,question in enumerate((a,b2)):
                pairs[s,b,j,:last]=[0,1,*question,3,2,*response[:-1]]
            label[b,j,end-1:last]=response
    assert flips==STEPS*BATCH//2
    assert np.array_equal(np.sort(pairs[0],axis=-1),np.sort(pairs[1],axis=-1))
    y=label!=-100
    assert np.array_equal(pairs[0][y],pairs[1][y]) and y.any(2).all()
    doc=dict(trials=signature(trials),terms=digest(kind),target=digest(label),account=[digest(x) for x in pairs],
             reversed=flips,held_overlap=0,answer_ticks=int(y.sum()),active=active,maximum=maximum,
             tasks=np.bincount(kind.ravel()).tolist())
    return pairs,label,kind,doc
