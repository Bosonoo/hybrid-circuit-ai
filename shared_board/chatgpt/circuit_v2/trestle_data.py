"""TRESTLE. Produce the common, audited lessons and a training-only contrast index."""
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
import trestle_cases as cases
from trestle_cases import exam,STEPS,ROWS,SEED,lock,stream as examples,signature
from autograph_course import TICKS,BATCH,CODE,EDGE,ANSWER,pack,ALPHABET,digest,sha,normalized

SOURCES=("portage_cases","trestle_cases","trestle_data","violin_cases","autograph_cases","autograph_course","longview_audit")


def code():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in SOURCES}


def folder(h,i):
    return h/("v2trestlelesson"+str(i))


def previous_course(h,i):
    q=previous.folder(h,i)
    cfg=json.loads((q/"settings.json").read_bytes())
    assert cfg["course"]==previous.freeze() and cfg["seed"]==i
    x=np.fromfile(q/"independent.u16",dtype="<u2").reshape(BATCH,STEPS*TICKS+1)
    assert digest(x)==cfg["schedule"]["independent"]["stream"]
    assert cfg["alphabet"]==ALPHABET and cfg["steps"]==STEPS
    return x,digest(x)


def mismatch(x,y):
    """Index in teacher target stream for the first differing answer after a common prefix."""
    def answer(seq):
        start=next(n for n,piece in enumerate(seq) if piece&EDGE)
        assert all(piece&ANSWER for piece in seq[start:])
        return start,[piece&CODE for piece in seq[start:]]
    a,u=answer(x)
    b,v=answer(y)
    assert u!=v and u[-1]==v[-1]==3
    pos=next(i for i,(m,n) in enumerate(zip(u,v)) if m!=n)
    assert u[:pos]==v[:pos]
    return (a+pos,u[pos],v[pos]),(b+pos,v[pos],u[pos])


def generate(h,i):
    assert i in (1,2,3)
    x,old=previous_course(h,i)
    # Last eight retained rows must agree with the paired parent exactly.
    base=h/("v2portagedata"+str(i))
    prior=json.loads((base/"settings.json").read_bytes())
    check=np.fromfile(base/"stream.u16",dtype="<u2").reshape(BATCH,-1)
    assert digest(check)==prior["stream"] and prior["prior"]==old
    for index in set(range(BATCH))-set(ROWS):
        assert np.array_equal(check[index],x[index])
    snapshot=[digest(row) for row in x]
    path=h/"v2books/edition1/alphabet.json"
    assert sha(path)==ALPHABET
    tokenizer=Tokenizer.from_file(str(path))
    def encode(text):
        sequence=[k+8 for k in tokenizer.encode(text).ids]
        assert all(8<=k<4096 for k in sequence)
        return sequence
    blocked=previous.forbidden()
    banned={normalized(exam.ask(t,q)) for t in (0,1) for q in range(8)}
    banned.update(normalized(cases.challenge(d,w,b)) for d in range(3) for w in (0,1,2) for b in (0,1))
    cue=re.compile(r"\b(olera|sam|violin)\b",re.I)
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
            q,order,scene,query,group=examples(i,u,k)
            proof.update(signature([q,order,scene,query,group]).encode())
            flip=order[0]^order[1]
            if q==6:
                assert flip==0 and query[0]!=query[1]
                tally["axis_query"]+=1
                if k%2:
                    assert scene==earlier_scene and (order[0]^earlier_j)==4
                    assert query==earlier_query and [v[1] for v in group]==[v[1] for v in earlier_group][::-1]
                earlier_scene,earlier_j,earlier_query,earlier_group=scene,order[0],query,group
            else:
                assert flip.bit_count()==1
                tally["axis_"+exam.AXES[flip.bit_length()-1]]+=1
            tally["task_"+exam.QUERIES[q]]+=2
            assert group[0][1]!=group[1][1]
            assert not set(scene[4:6])==set(exam.COLOURS)
            assert not set(scene[6:8])==set(exam.ROUTES)
            assert all(thing not in scene for thing in ("Olera","Sam","violin"))
            assert all(normalized(q_) not in banned for q_ in query)
            seqs=[pack([(msg,y)],encode) for msg,y in group]
            positions[u,2*k:2*k+2]=mismatch(*seqs)
            for n,(raw,values) in enumerate(zip(group,seqs,strict=True)):
                message,answer=raw
                unique.add(signature(message))
                overlap+=int(bool(cue.search(message)) or normalized(message) in blocked)
                assert len(values)<TICKS and len(answer.split())==1
                labels[answer]+=1
                maximum=max(maximum,len(values))
                tally["contacts"]+=len(values)
                tally["teacher"]+=sum(bool(v&ANSWER) for v in values)
                idx=2*k+n
                row=ROWS[idx]
                x[row,start:start+TICKS]=0
                x[row,start:start+len(values)]=values
                at,gold,rival=map(int,positions[u,idx])
                assert (x[row,start+at]&CODE)==gold and bool(x[row,start+at]&ANSWER)
                assert gold!=rival
                tally["different_at_start"]+=bool(x[row,start+at]&EDGE)
    assert tally["task_red_route"]==6144 and tally["axis_query"]==3072
    assert all(tally["task_"+k]>0 for k in exam.QUERIES)
    assert not overlap and all(labels[n] for n in (*exam.COLOURS,*exam.ROUTES,exam.HOME,"none"))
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
