"""One follow-up screen of matched visual collisions after the single revision."""
import argparse
from pathlib import Path
import random
import sys
import json
import time
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from visitkeys import reference,FIXTURE
from postmark_make import paint
from postmark_cases import SCHOOL,LETTERS,TARGETS
from postmark_mount import mount
from postmark_run import trial


def pairs():
    rng=random.Random(831424)
    used=set(SCHOOL+TARGETS)
    for j in range(16):
        pos=0 if j<8 else (1 if j<12 else 2)
        while True:
            v="".join(rng.choices(LETTERS,k=2))
            a,b=[v[:pos]+k+v[pos:] for k in "dq"]
            if a not in used and b not in used:
                break
        used.update([a,b])
        yield j,pos,a,b


def extra():
    for j,_,a,b in pairs():
        for i,name in enumerate((a,b)):
            ix=j*2+i
            yield "new",762620+ix,ix,name,ix%2,16,True


def narrow(f):
    out=[]
    for k in range(2):
        for n,s in enumerate(("aa","rj","vt","ap","ak","mq")):
            d,u=paint(f,s+"d",k)
            q,v=paint(f,s+"q",k)
            assert u==v
            delta=d!=q
            x=u[-1]
            out.append(dict(font=18+3*k,index=n,all=int(delta.sum()),
                            onset=int(delta[:,x-8:x+9].sum()),shifted=int(delta[:,x-2:x+15].sum())))
    return out


def run(f,kind,seed,root):
    dest=root/("v2postmarkr"+kind+str(seed))
    base=json.loads((dest/"result.json").read_bytes())
    hand,proof=mount(root,kind,seed,edition="postmarkr")
    assert proof["weights"]==base["weights"]
    rows=[]
    tapes=[]
    t=time.monotonic()
    for case in extra():
        r,x=trial(f,hand,case)
        rows.append(r)
        tapes.append(x)
    outfile=dest/"fresh.npz"
    with outfile.open("xb") as z:
        np.savez_compressed(z,*tapes)
    result=dict(kind=kind,seed=seed,fixture=FIXTURE,results=rows,pixels=narrow(f),
                actions=sha256(outfile.read_bytes()).hexdigest(),seconds=time.monotonic()-t,**proof)
    with (dest/"fresh.json").open("x",encoding="ascii") as out:
        json.dump(result,out,allow_nan=False)
    print(kind,seed,"new delayed retries",sum(r["full"] for r in rows))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("kind",choices=("rc","gru"))
    q.add_argument("seed",type=int,choices=(1,2,3))
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    a=q.parse_args()
    run(reference(a.fixture),a.kind,a.seed,a.root)
