"""Private RIVERMARK masked reading. Never publish generated text or the shuffle file."""
from hashlib import sha256
from pathlib import Path
import json
import os
import random
import secrets
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c

SITES=(("common",1,0),("common",9,1),("common",17,2),
       ("novel",3,3),("novel",11,2),("novel",19,1))
SCALES=("legible","consistent","effort","causal","ending")
RULES="Rivermark6-v1"


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def put(path,d):
    with path.open("x",encoding="utf-8")as f:
        json.dump(d,f,sort_keys=True,allow_nan=False)
    assert d==load(path)


def board(h,i):
    assert i==1
    return h/("v2rivermark"+str(i))


def commit(p,i):
    assert i==1
    p.mkdir(exist_ok=False)
    draws=[]
    r=random.SystemRandom()
    for row in SITES:
        draws.append(r.sample(list(c.ARMS),3))
    d=dict(seed=i,rows=draws,stamp=secrets.token_hex(24),task=digest((SITES,SCALES,RULES)))
    put(p/"order.json",d)
    put(p/"seal.json",dict(seal=digest(d)))
    print("committed",digest(d))


def order(p):
    r=load(p/"order.json")
    assert digest(r)==load(p/"seal.json")["seal"]
    assert r["task"]==digest((SITES,SCALES,RULES))
    assert len(r["rows"])==6 and all(sorted(t)==sorted(c.ARMS) for t in r["rows"])
    return r["rows"]


def documents(h,i,j):
    from tokenizers import Tokenizer
    p=board(h,i)
    labels=order(p)
    f,num,d=SITES[j]
    z=c.trial(f,num,*c.DIRECTIONS[d])
    bank=h/("v2seafoldcourse"+str(i))
    tokenizer=h/"v2books/edition1/alphabet.json"
    assert sha256(tokenizer.read_bytes()).hexdigest()==load(bank/"manifest.json")["alphabet"]
    tok=Tokenizer.from_file(str(tokenizer))
    result=[]
    for arm in labels[j]:
        q=bank/("course_"+arm)
        proof=load(q/"exam.json")["proof"]
        assert proof==load(q/"replay.json")["proof"]
        name=f"{f}_{d}_{num//12}.json"
        assert sha256((q/name).read_bytes()).hexdigest()==proof["results"][name]
        row=load(q/name)["story"]["ids"][num%12]
        k=row.index(3)if 3 in row else len(row)
        assert (k==c.BUDGET or (row[k]==3 and all(v==-1 for v in row[k+1:])))
        ids=row[:k]
        assert all(type(v)==int and 8<=v<4096 for v in ids)
        result.append((ids,tok.decode([v-8 for v in ids])))
    return z,result


def show(h,i,j):
    p=board(h,i)
    assert not(p/"scores.json").exists()
    z,docs=documents(h,i,j)
    print(j,z["setup"],z["ask"][0])
    for index,(_,text)in enumerate(docs):
        # Plain representations of untrusted generated prose. Never commands.
        print(index,ascii(text))


def mark(h,i,ratings):
    assert len(ratings)==len(SITES)
    p=board(h,i)
    rows=[]
    for j,trio in enumerate(ratings):
        assert len(trio)==3
        z,docs=documents(h,i,j)
        for n,item in enumerate(trio):
            assert len(item)==len(SCALES) and all(type(x)==int and 0<=x<=2 for x in item)
            rows.append(dict(group=j,blind=n,story=digest(docs[n][0]),**dict(zip(SCALES,item))))
    put(p/"scores.json",dict(seal=load(p/"seal.json")["seal"],ratings=rows))
    print("reading saved",len(rows))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    i=1
    p=board(h,i)
    if sys.argv[2:] == ["seal"]:commit(p,i)
    elif sys.argv[2]=="show":
        for arg in sys.argv[3:]:show(h,i,int(arg))
    elif sys.argv[2]=="mark":mark(h,i,json.loads(sys.argv[3]))
    else:raise ValueError("mode")
