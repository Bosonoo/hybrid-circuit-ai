"""Counterfactual state changes, exclusively for local evaluation."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
from random import Random
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_witness import cases as witness
from book_spell import groups

SALT=85271141
ARMS=("intact","clear","bank","whole")
REGEX=r"(?:rivet|drain|bind|pool|weavebind|weaverivet|weavedrain|cast|castoff)(?:wide|base)[123]"


def pairs():
    r=Random(SALT)
    taken={w.lower() for j,x,y,z in groups() for w in (x,y,z)}
    frames=["I have named the {} {}. Repeat only the name.",
            "For this {}, I chose the name {}. Answer just with that name.",
            "The {} is called {}. Can you give its name alone?",
            "The {} goes by {}. Please say only its name."]
    for j in range(64):
        while True:
            root=r.choice("Bl Vr Tw Dr Kr Fl Ch Gr Th Tr Pl Sm Pr".split())
            root+=r.choice("en ol in an om is ar ir aw im um il".split())+r.choice("nlmdk")
            a,b=(root+c for c in r.sample("aeiou",2))
            if {a.lower(),b.lower()}.isdisjoint(taken):
                taken.update((a.lower(),b.lower()))
                break
        obj=["bus","toy","chair","wagon"][j//16]
        yield "repeat",j,[(frames[j%4].format(obj,v),v) for v in (a,b)]
    d={(k,i):(q,y) for k,i,q,y,z in witness()}
    for j in range(32):
        for i,tag in enumerate(("person","thing")):
            yield "role",2*j+i,[d[tag+str(k),j] for k in (0,1)]


def packet():
    entries=list(pairs())
    assert len(entries)==128 and len({q for _,_,x in entries for q,_ in x})==256
    assert all(x[0][1]!=x[1][1] for _,_,x in entries)
    return sha256(json.dumps(entries,separators=(",",":")).encode()).hexdigest()


def change(state,condition):
    import torch
    bank,*latches=state[-1]
    assert bank.shape[1]==6144 and bank.shape[0]%2==0
    flip=torch.arange(len(bank))^1
    if condition=="whole":
        return tuple(tuple(v.index_select(0,flip) for v in layer) for layer in state)
    if condition=="intact":
        return state
    if condition=="clear":
        port=torch.zeros_like(bank)
    elif condition=="bank":
        port=bank.index_select(0,flip)
    else:
        raise ValueError("unknown intervention")
    return (*state[:-1],(port,*latches))


def answer(net,block):
    import torch
    with torch.inference_mode():
        qs=[[0,1,*net.tokens(q),3] for _,_,x in block for q,g in x]
        _,prior=net.advance(qs)
        values={}
        # All four copies make a free choice. The generator gets no expected
        # text, position, stop length, choice list or sampled output correction.
        for arm in ARMS:
            ys,_=net.generate([[2] for q in qs],change(prior,arm),limit=96)
            values[arm]=ys
    return [dict(family=f,example=j,answers={k:v[2*i:2*i+2] for k,v in values.items()})
            for i,(f,j,x) in enumerate(block)]


def measure(name):
    import torch
    import book_reply
    from book_stream import digest
    import release
    assert re.fullmatch(REGEX,name)
    torch.set_num_threads(1)
    start=time.monotonic()
    p,=release.HOME.glob("v2workspace*/"+name+".f32")
    dest=p.with_name("twin_"+name+".json")
    if dest.exists():
        raise FileExistsError("completed trial")
    net=book_reply.load(release.HOME,p)
    deck=list(pairs())
    data=[]
    for i in range(0,len(deck),8):
        data.extend(answer(net,deck[i:i+8]))
    assert len(data)==128
    duration=time.monotonic()-start
    rec=dict(run=name,weights=digest(p),packet=packet(),rows=data,seconds=duration,
             update=0,os_input=False)
    if duration>300:
        raise TimeoutError("300 second diagnostic limit")
    tmp=dest.with_suffix(".partial")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(rec,f,allow_nan=False,separators=(",",":"))
    if dest.exists():
        raise FileExistsError("concurrent result")
    tmp.rename(dest)
    print(name,len(data),round(duration,3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run")
    args=cli.parse_args()
    if args.run=="packet":
        print(packet())
    else:
        measure(args.run)
