"""Encode synthetic examples. Local-only. Inputs built from a fixed public generator."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marbling_fiction as c
from incharacter_lesson import alphabet
from local_headroom import wait_disk


def mark(value):
    return hashlib.sha256(value).hexdigest()


def unique(path,raw):
    if not path.exists():
        with path.open("xb")as f:f.write(raw)
    assert path.read_bytes()==raw
    return mark(raw)


def raw(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def questions(tok):
    def owner(q):return [1,*tok(q),3,2]
    blocked=set(c.original.reserved())
    decks={}
    for which in c.FORMS:
        deck=[]
        for d in range(4):
            msg=[c.scenario(which,j,d)[1]for j in range(c.N)]
            blocked.update(msg)
            deck.append([[0,*owner(t)]for t in msg])
        for j in range(c.N):
            ids=[deck[d][j]for d in range(4)]
            assert len(set(map(tuple,ids)))==4 and all(Counter(s)==Counter(ids[0])for s in ids)
        decks[which]=deck
    asks=[[q.format(t)for t in c.EDITS]for q in c.CHECK]
    for qs in asks:blocked.update(qs)
    blocked.update(c.OPEN)
    decks["later"]=[[owner(q)for q in qs]for qs in asks]
    decks["open"]=[[0,*owner(t)]for t in c.OPEN]
    # Precomputed identical noise for assignments, wordings, models and seeds.
    rng=np.random.default_rng(161539)
    decks["draft"]=rng.random((768,c.N)).tolist()
    decks["wide"]=rng.random((2048,c.N)).tolist()
    return decks,blocked


def produce(h,i):
    tok=alphabet(h)
    test,reserved=questions(tok)
    blocked=set(tuple(tok(t))for t in reserved)
    batch=np.zeros((c.STEPS,c.BATCH,c.TICKS),dtype="<i2")
    # First 5 columns are ordinary turn supervision. Last 6 are
    # training-only positions and consequence targets, never inputs.
    v=np.full((c.STEPS,c.BATCH,5,11),-100,dtype="<i2")
    v[:,:,:,(0,5)]=0
    stories=[]
    used=set()
    calls=Counter()
    words=[]
    length=answers=count=0
    for j,streams in enumerate(c.generate(i)):
        assert len(streams)==c.BATCH
        for b,(turns,marks)in enumerate(streams):
            seq=[0]
            for u,(q,a,targets) in enumerate(turns):
                contact=tok(q)
                assert q not in reserved and tuple(contact)not in blocked
                used.add(tuple(contact))
                seq.extend([1,*contact,3,2])
                v[j,b,u,:5]=[len(seq)-1,*targets]
                reply=tok(a)if a else []
                if u==0 and marks is not None:
                    n,t,spans=marks
                    assert b<4 and len(spans)==4 and targets[-1]==2
                    for l,s in enumerate(("",*spans)):
                        prev=tok(s)if s else []
                        assert reply[:len(prev)]==prev and a.startswith(s)
                        v[j,b,l,5:]=[len(seq)-1+len(prev),*targets[:3],
                                     n if l>=1 else -100,t if l>=2 else -100]
                    stories.append(a)
                    words.append(len(c.root.words(a)))
                assert (not a)==(targets[-1]==0)
                seq.extend([*reply,3])
                answers+=len(reply)+1
                calls[targets[-1]]+=1
            assert len(seq)<=c.TICKS
            count+=len(seq)
            length=max(length,len(seq))
            batch[j,b,:len(seq)]=seq
    assert sum(calls.values())==27648 and len(stories)==4096
    info=dict(seed=i,pieces=count,answers=answers,maximum=length,blocked=len(blocked),
        unique=len(used),calls=[calls[k]for k in range(7)],stories=mark(raw(stories)),calls_total=sum(calls.values()),
        messages=mark(raw(sorted(used))),split=mark(raw(sorted(blocked))),
        language=[min(words),sum(words),max(words)])
    return {"dialogue.i16":batch.tobytes(),"forecast.i16":v.tobytes(),"branches.json":raw(test)},info


def save(h,i):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    wait_disk(h)
    root=h/("v2marbling"+str(i))
    outputs,info=produce(h,i)
    info["files"]={name:mark((Path(__file__).resolve().parent/(name+".py")).read_bytes())for name in
                   ("marbling_fiction","marbling_data","foreshadow_cases","wishbone_cases","interlude_cases","incharacter_cases",
                    "incharacter_lesson","crossorder_lesson")}
    root.mkdir(exist_ok=True)
    wait_disk(root)
    info["payload"]={k:unique(root/k,src)for k,src in outputs.items()}
    digest=unique(root/"deck.json",raw(info))
    print("deck",i,info["maximum"],info["unique"],info["pieces"],info["answers"],digest,flush=True)


if __name__=="__main__":save(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
