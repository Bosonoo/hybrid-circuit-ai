"""DRAMATURGY. Local masked reading on generated synthetic examples only.

Show no condition labels or mechanical scores. Do not publish the display.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import secrets
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
from cuebook_wire import ARMS

SITES=(("common",2,1),("common",10,2),("common",18,3),("novel",4,0),("novel",12,3),("novel",20,2))
DIM=("legible","physical","situation","reason","ending","original")
SEAL="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def read(f):return json.loads(f.read_bytes())
def code(f):return sha256(f.read_bytes()).hexdigest()
def create(f,o):
    with f.open("xb")as out:out.write(json.dumps(o,allow_nan=False,sort_keys=True).encode("ascii"))


def root(h,i):
    assert i in (1,2,3)
    return h/("v2dramaturgy"+str(i))


def large(h,i):
    return h/("v2cuebookonceballadlarge"+str(i))/"cuebook"


def commit(h,i):
    p=root(h,i)
    p.mkdir(exist_ok=False)
    order=[secrets.SystemRandom().sample(list(ARMS),len(ARMS))for _ in SITES]
    create(p/"order.json",dict(sites=SITES,dimensions=DIM,draws=order,seed=i,noise=secrets.token_hex(24)))
    create(p/"seal.json",dict(seed=i,sites=c.signature(SITES),scale=c.signature(DIM),order=code(p/"order.json")))
    print(i,code(p/"seal.json"))


def ordering(h,i):
    p=root(h,i)
    lock=read(p/"seal.json")
    assert lock==dict(seed=i,sites=c.signature(SITES),scale=c.signature(DIM),order=code(p/"order.json"))
    doc=read(p/"order.json")
    assert doc["sites"]==list(map(list,SITES))and doc["dimensions"]==list(DIM)and doc["seed"]==i
    assert len(doc["draws"])==len(SITES)and all(sorted(x)==sorted(ARMS) for x in doc["draws"])
    return doc["draws"]


def example(h,i,g):
    from tokenizers import Tokenizer
    book=h/"v2books/edition1/alphabet.json"
    assert code(book)==SEAL
    tok=Tokenizer.from_file(str(book))
    p=large(h,i)
    form,j,d=SITES[g]
    data=read(p/"exam.json")["proof"]
    assert data==read(p/"replay.json")["proof"]
    k=f"{form}_{d}_{j//12}.json"
    x=c.trial(form,j,*c.DIRECTIONS[d])
    docs=[]
    for label in ordering(h,i)[g]:
        q=p/(label+"_"+k)
        assert code(q)==data["results"][label][k]
        text=read(q)["output"]["story"]["ids"][j%12]
        if 3 in text:
            t=text.index(3)
            assert all(v==-1 for v in text[t+1:])
            text=text[:t]
        else:assert len(text)==192
        assert all(8<=v<4096 for v in text)
        story=tok.decode([v-8 for v in text])
        docs.append(story)
    return x["setup"]+" "+x["ask"][0],docs


def display(h,i,g):
    prompt,docs=example(h,i,g)
    print(g,ascii(prompt))
    for ix,s in enumerate(docs):
        same=docs.index(s)
        print(ix,ascii(s) if ix==same else "same as "+str(same))


def judge(h,i,ratings):
    output=[]
    for g,marks in enumerate(ratings):
        prompt,docs=example(h,i,g)
        assert len(marks)==4
        for j,row in enumerate(marks):
            assert len(row)==6 and all(type(x)==int and 0<=x<=2 for x in row)
            assert row==marks[docs.index(docs[j])]
            output.append(dict(site=g,blind=j,content=c.signature(docs[j]),**dict(zip(DIM,row,strict=True))))
    assert len(output)==24
    p=root(h,i)
    create(p/"marks.json",dict(ratings=output,seal=code(p/"seal.json")))
    print("Ratings sealed",i,code(p/"marks.json"))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    mode=sys.argv[2]
    if mode=="seal":
        for i in (1,2,3):commit(h,i)
    elif mode=="show":
        for g in map(int,sys.argv[4:]):display(h,int(sys.argv[3]),g)
    elif mode=="record":
        judge(h,int(sys.argv[3]),json.loads(sys.argv[4]))
    else:raise ValueError("task")
