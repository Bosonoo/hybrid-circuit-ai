"""Measure held strip readings before the control study. Local images only."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from postmark_cases import LETTERS,TARGETS
from postmark_mount import load
from postmark_optic import levels,align,read_bands
from porthole_practice import board
from visitkeys import reference,FIXTURE


def grade(f,p):
    records=[]
    for i,word in enumerate(TARGETS):
        d=board(f,952310+i,word,i%2,True)
        for j in range(4):
            d.text=word[:j]
            img=np.asarray(d.frame())
            bands=read_bands(img)
            data,ex=align(p,levels(bands))
            row=dict(index=i,length=j,light=sha256(bands.tobytes()).hexdigest())
            for n,k in enumerate(("cue","echo")):
                pred=data[n].argmax(1).tolist()
                gold=[LETTERS.index(v) for v in (word if n==0 else word[:j])]
                gold+=([26]*(3-len(gold)))
                row[k]=int(pred==gold and not ex[n])
                row[k+"_slots"]=sum(x==y for x,y in zip(gold,pred))
                row[k+"_extra"]=int(ex[n])
                row[k+"_count"]=sum(a!=26 for a in pred)
            records.append(row)
    return records


def run(f,root,seed,edition="postmark"):
    folder=root/("v2"+edition+"eye"+str(seed))
    p,fit=load(folder,"optics")
    rows=grade(f,p)
    doc=dict(seed=seed,optics=fit["weights"],fixture=FIXTURE,results=rows)
    result=folder/"readings.json"
    with result.open("x",encoding="ascii") as g:
        json.dump(doc,g)
    for k in ("cue","echo"):
        print(seed,k,[sum(r[k] for r in rows if r["length"]==j) for j in range(4)],
              "wrong",[(r["index"],r["length"]) for r in rows if not r[k]][:16],flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("seed",type=int,choices=(1,2,3))
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    q.add_argument("--edition",default="postmark",choices=("postmark","postmarkr"))
    a=q.parse_args()
    run(reference(a.fixture),a.root,a.seed,a.edition)
