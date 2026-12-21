"""AUTHORSHIP. Produce the common, audited lessons and a training-only contrast index."""
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import argparse
import sys
import re
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_course as previous
import authorship_cases as cases
import portage_data as source
from authorship_cases import test,STEPS,ROWS,SEED,lock,examples,signature
from autograph_course import TICKS,BATCH,CODE,EDGE,ANSWER,pack,ALPHABET,digest,sha,normalized

SOURCES=("authorship_cases","authorship_data","giftbox_cases","portage_cases","portage_data","violin_cases","autograph_cases","autograph_course","longview_audit")


def code():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in SOURCES}


def folder(h,i):
    return h/("v2authorshipdata"+str(i))


def previous_course(h,i):
    q=source.folder(h,i)
    cfg=json.loads((q/"settings.json").read_bytes())
    assert cfg["code"]==source.code() and cfg["lock"]==source.lock() and cfg["seed"]==i
    x=np.fromfile(q/"stream.u16",dtype="<u2").reshape(BATCH,STEPS*TICKS+1)
    assert digest(x)==cfg["stream"]
    assert cfg["alphabet"]==ALPHABET and cfg["steps"]==STEPS
    return x,digest(x)


def mismatch(x,y):
    def last(seq):
        points=[n for n,piece in enumerate(seq) if piece&EDGE]
        assert len(points)==4
        return points[-1]
    a,b=last(x),last(y)
    l,r=source.mismatch(x[a:],y[b:])
    return (a+l[0],*l[1:]),(b+r[0],*r[1:])


def generate(h,i):
    assert i in (1,2,3)
    x,old=previous_course(h,i)
    snapshot=[digest(row) for row in x]
    path=h/"v2books/edition1/alphabet.json"
    assert sha(path)==ALPHABET
    tokenizer=Tokenizer.from_file(str(path))
    def encode(text):
        sequence=[k+8 for k in tokenizer.encode(text).ids]
        assert all(8<=k<4096 for k in sequence)
        return sequence
    held=[test.request(j) for j in range(test.N)]+[test.PAUSE]
    held+=[test.change(s,r) for s,r in test.HISTORIES]
    held+=[m for line in test.QUERIES for m in line]
    banned={normalized(m) for m in held}|previous.forbidden()
    positions=np.zeros((STEPS,len(ROWS),3),dtype="<u2")
    tally=Counter()
    labels=Counter()
    overlap=0
    proof=sha256()
    unique=set()
    maximum=0
    for u in range(STEPS):
        start=1+u*TICKS
        for k in range(4):
            group,meta=examples(i,u,k)
            q,sw,a,b,c,d,left,right,p,n=meta
            proof.update(signature([group,meta]).encode())
            assert {a,b}=={c,d} and len({a,b})==2 and left!=right
            assert set((a,b))!=set(test.COLOURS) and set((left,right))!=set(test.PLACES)
            assert [m for m,y in group[0]]==[m for m,y in group[1]]
            assert group[0][0][1]!=group[1][0][1] and group[0][-1][1]!=group[1][-1][1]
            assert group[0][1:3]==group[1][1:3]
            tally["switch_"+str(sw)]+=2
            tally["task_"+str(q)]+=2
            unique.add(signature([m for m,y in group[0]]))
            seqs=[pack(dialogue,encode) for dialogue in group]
            positions[u,2*k:2*k+2]=mismatch(*seqs)
            for j,(raw,values) in enumerate(zip(group,seqs,strict=True)):
                message,answer=raw[-1]
                opening=raw[0][1]
                present=(a,b)[(opening==b)^sw]
                goal=(opening,present,left if present==c else right)[q]
                assert answer==goal and raw[1][1]==raw[2][1]=="OK"
                overlap+=sum(normalized(m) in banned for m,_ in raw)
                assert len(values)<TICKS and len(answer.split())==1
                labels[answer]+=1
                maximum=max(maximum,len(values))
                tally["contacts"]+=len(values)
                tally["teacher"]+=sum(bool(v&ANSWER) for v in values)
                idx=2*k+j
                row=ROWS[idx]
                x[row,start:start+TICKS]=0
                x[row,start:start+len(values)]=values
                at,gold,rival=map(int,positions[u,idx])
                assert (x[row,start+at]&CODE)==gold and bool(x[row,start+at]&ANSWER)
                assert gold!=rival
                tally["different_at_start"]+=bool(x[row,start+at]&EDGE)
    assert all(2728<=tally["task_"+str(k)]<=2732 for k in range(3))
    assert not overlap and all(labels[n] for n in (*test.COLOURS,*test.PLACES))
    assert not x[:,0].any() and not np.any((x&CODE)==7)
    assert not x[ROWS,::TICKS].any()
    stamps=[digest(row) for row in x]
    assert {j for j,(l,r) in enumerate(zip(snapshot,stamps,strict=True)) if l!=r}==set(ROWS)
    return (x,positions),dict(seed=i,salt=SEED,code=code(),lock=lock(),prior=old,alphabet=ALPHABET,
          steps=STEPS,batch=BATCH,ticks=TICKS,rows=list(ROWS),episodes=STEPS*len(ROWS),counts=dict(tally),
          distinct=len(unique),max_used=maximum,row_hashes=stamps,unique_answers=len(labels),
          answer_counts=signature(labels),teacher=proof.hexdigest(),stream=digest(x),contrasts=digest(positions),
          previously_unseen_pairings=1,overlap=overlap)


def create(h,i,verify=False):
    data,report=generate(h,i)
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=False)
        for f,obj in zip(("stream.u16","against.u16"),data,strict=True):
            with (p/f).open("xb") as out:
                out.write(obj.tobytes())
        with (p/"settings.json").open("x",encoding="utf8") as out:
            json.dump(report,out,sort_keys=True)
    assert sha(p/"stream.u16")==report["stream"] and sha(p/"against.u16")==report["contrasts"]
    assert report==json.loads((p/"settings.json").read_bytes())
    print(i,report["lock"],report["distinct"],report["max_used"],report["overlap"],
          report["counts"],sha(p/"settings.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    for seed in args.i:
        create(args.h,seed,args.verify)
