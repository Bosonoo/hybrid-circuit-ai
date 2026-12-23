"""Encode synthetic examples. Local-only. Inputs built from a fixed public generator."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_cases as c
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
    def owner(s):return [1,*tok(s),3,2]
    panel=[]
    blocked=c.original.reserved()
    for d in range(4):
        bank=[]
        for j in range(24):
            row=c.scene("far",j,d)
            ids=tok(row["setup"])
            heard={"context":[0,1,*ids]}
            for field,q in zip(c.root.BRANCHES,row["ask"],strict=True):
                msg=row["setup"]+" "+q
                z=tok(msg)
                assert z[:len(ids)]==ids
                heard[field]=z[len(ids):]+[3,2]
                blocked.add(msg)
            bank.append(heard)
        panel.append({k:[x[k]for x in bank]for k in heard})
    for j in range(24):
        for f in c.root.BRANCHES:
            four=[z["context"][j]+z[f][j]for z in panel]
            assert len(set(map(tuple,four)))==4 and all(Counter(x)==Counter(four[0])for x in four)
    later=[]
    for k in range(4):
        for j in c.HELD:
            for d in range(4):
                messages,_=c.interrupted(j,d,k)
                blocked.update(messages)
                later.append([([0]if a==0 else [])+owner(t)for a,t in enumerate(messages)])
    assert len(blocked)==1412 and len(later)==128
    return dict(far=panel,later=later),blocked


def produce(h,i):
    assert i in (1,2,3)
    tok=alphabet(h)
    extra,reserved=questions(tok)
    blocked=set(tuple(tok(t))for t in reserved)
    batch=np.zeros((c.STEPS,c.BATCH,c.TICKS),dtype="<i2")
    # Zero means absent for the source position only. Ignore target = -100.
    labels=np.zeros((c.STEPS,c.BATCH,4,5),dtype="<i2")
    labels[:,:,:,1:]=-100
    story=[]
    calls=Counter()
    length=answers=count=0
    used=set()
    for j,histories in enumerate(c.generate(i)):
        for b,turns in enumerate(histories):
            seq=[0]
            assert len(turns)<=4
            for u,(q,a,t) in enumerate(turns):
                input_ids=tok(q)
                assert tuple(input_ids)not in blocked and q not in reserved
                used.add(tuple(input_ids))
                seq.extend([1,*input_ids,3,2])
                labels[j,b,u]=[len(seq)-1,*t]
                reply=tok(a)if a else []
                seq.extend([*reply,3])
                answers+=len(reply)+1
                calls[t[-1]]+=1
                assert (not a)==(t[-1]==0)
                if t[-1]==2:story.append(a)
            assert len(seq)<=c.TICKS
            length=max(length,len(seq))
            count+=len(seq)
            batch[j,b,:len(seq)]=seq
    assert sum(calls.values())==31744 and len(story)==3584
    info=dict(seed=i,pieces=count,answers=answers,maximum=length,blocked=len(blocked),
        unique=len(used),calls=[calls[k]for k in range(7)],stories=mark(raw(story)),
        messages=mark(raw(sorted(used))),split=mark(raw(sorted(blocked))))
    return {"dialogue.i16":batch.tobytes(),"forecast.i16":labels.tobytes(),"branches.json":raw(extra)},info


def save(h,i):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    wait_disk(h)
    root=h/("v2foreshadow"+str(i))
    outputs,info=produce(h,i)
    info["files"]={name:mark((Path(__file__).resolve().parent/(name+".py")).read_bytes())for name in
                   ("foreshadow_cases","foreshadow_data","wishbone_cases","interlude_cases","incharacter_cases",
                    "incharacter_lesson","crossorder_lesson")}
    root.mkdir(exist_ok=True)
    wait_disk(root)
    info["payload"]={k:unique(root/k,src)for k,src in outputs.items()}
    digest=unique(root/"deck.json",raw(info))
    print("deck",i,info["maximum"],info["unique"],info["pieces"],info["answers"],digest,flush=True)


if __name__=="__main__":save(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
