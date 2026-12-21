"""SCRIPTORIUM. Make one course per seed, shared between families and memory conditions."""
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from collections import Counter
from hashlib import sha256
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_lessons as lessons
from scriptorium_cases import blocked,ROWS,STEPS,SEED,lock,signature
from portage_data import previous_course
from autograph_course import forbidden,BATCH,TICKS,ALPHABET,CODE,GOLD,ANSWER,digest,normalized,sha
from orchard_pack import FORBID,NEVER,target,unpack

FILES=("scriptorium_data","scriptorium_lessons","scriptorium_cases","midstream_cases",
       "autograph_cases","autograph_course","portage_data","longview_audit","orchard_pack",
       "spindle_pack","refrain_pack","refrain_lessons","book_lantern","book_storybank","book_shelves")
SEAL="50fa2c569826748d44ace1dc1353614006522c4a79892c0bd6d4e26af738f4ad"


def code():
    return {s:sha(Path(__file__).with_name(s+".py")) for s in FILES}


def folder(h,i):
    return h/("v2scriptoriumdata"+str(i))


def permitted(story,allow,ban):
    voices=[]
    for q,r in story:
        assert normalized(q) not in ban
        voices.extend((("user",q),("assistant",r)))
    return (not any(FORBID.search(w) or NEVER.search(w) for _,w in voices) and allow(voices))


def build(codec,job,item,twins,stories):
    # The first generated name is a free choice. Apply no pairwise pressure to it.
    # A contrast targets only the first differing token of each subsequent name.
    rows=[]
    spans=[]
    assert [q for q,_ in stories[0]]==[q for q,_ in stories[1]]
    for name,turns in zip(twins,stories,strict=True):
        row=[0]
        marks=[]
        for msg,answer in turns:
            detail=codec.encode(answer)
            part=target(codec,msg,answer,[name,item,job],len(answer.split())<=12)
            offset=len(row)+len(part)-len(detail.ids)-1
            cursor=0
            for m in re.finditer(r"\b"+re.escape(name)+r"\b",answer):
                while cursor<len(detail.ids) and detail.offsets[cursor][1]<=m.start():
                    cursor+=1
                start=cursor
                while cursor<len(detail.ids) and detail.offsets[cursor][0]<m.end():
                    cursor+=1
                assert cursor>start
                marks.append((offset+start,offset+cursor))
            row.extend(part)
        assert marks and turns[0][1].startswith((name+" ",name+","))
        rows.append(row)
        spans.append(marks)
    if len(rows[0])!=len(rows[1]) or spans[0]!=spans[1]:
        return
    tokens=np.array(rows,dtype="<u2")
    differences=set(np.flatnonzero(tokens[0]!=tokens[1]))
    contrasts=np.zeros_like(tokens)
    for j,(start,end) in enumerate(spans[0]):
        variable=[m for m in range(start,end) if m in differences]
        if not variable:
            return
        distances=set(variable)
        differences-=distances
        if j:
            q=variable[0]
            assert np.all(tokens[:,q]&ANSWER) and np.all(tokens[:,q]&GOLD)
            contrasts[:,q]=tokens[::-1,q]&CODE
    if differences or not contrasts.any():
        return
    return tokens,contrasts


def generate(h,i,codec,supply):
    assert i in (1,2,3) and lock()==SEAL
    x,old=previous_course(h,i)
    stamps=[digest(r) for r in x]
    allow,pool,groups,types=supply
    ban=forbidden()|{normalized(s) for s in blocked()}
    seed=SEED+i*164519
    used=Counter()
    count=Counter()
    picks=sha256()
    against=np.zeros_like(x)
    for g in range(0,len(ROWS),2):
        shifted=ROWS[g:g+2]
        large=g<4
        rng=random.Random(seed+113*g)
        dest=np.asarray(shifted)
        draw=list(pool)
        index=len(draw)
        x[dest]=0
        cursor=serial=attempts=0
        prefix="long" if large else "short"
        while cursor<x.shape[1]:
            attempts+=1
            if attempts>32000:
                raise RuntimeError(("few chapters",cursor,count))
            if index==len(draw):
                rng.shuffle(draw)
                index=0
            sample=lessons.script(rng,large,draw[index],groups,serial)
            index+=1
            if sample is None:
                continue
            src,topic,job,item,names,stories=sample
            if not all(permitted(st,allow,ban) for st in stories):
                count["excluded"]+=1
                continue
            data=build(codec,job,item,names,stories)
            if data is None:
                count["shape"]+=1
                continue
            seq,foil=data
            n=seq.shape[1]
            if n>(4050 if large else TICKS):
                count["length"]+=1
                continue
            # Stop before a partial long story. Any small remainder is padding.
            if cursor+n>x.shape[1]:
                break
            x[dest,cursor:cursor+n]=seq
            against[dest,cursor:cursor+n]=foil
            if src is not None:
                used[src]+=1
            count[prefix]+=1
            count[prefix+"_"+topic]+=1
            count[prefix+"_carry"]+=serial%2
            count[prefix+"_steps"]+=2*n
            count[prefix+"_contrasts"]+=int(np.count_nonzero(foil))
            picks.update(signature([g,cursor,n,src,topic,names,job,item,digest(seq)]).encode())
            cursor+=n
            serial+=1
        assert x.shape[1]-cursor<=(4050 if large else TICKS)
        count[prefix+"_padding"]+=2*(x.shape[1]-cursor)
    assert np.all(x[:,0]==0) and not np.any((x&CODE)==7)
    assert set(j for j,row in enumerate(x) if digest(row)!=stamps[j])==set(ROWS)
    assert len(used)>=65 and count["long"]>=100 and count["short"]>=800
    assert count["long_contrasts"]>=400 and count["short_contrasts"]>=800
    for j,k in zip(ROWS[::2],ROWS[1::2],strict=True):
        for a,b in ((j,k),(k,j)):
            yes=against[a]>0
            assert np.all(against[a,yes]==(x[b,yes]&CODE))
            assert not np.any((x[a,yes]&CODE)==against[a,yes])
            assert np.all(x[a,yes]&ANSWER) and np.all(x[a,yes]&GOLD)
    hold={normalized(s) for s in blocked()}
    overlap=0
    for row in x:
        for speaker,msg in unpack(row&CODE,codec):
            if speaker==1:
                count["owner"]+=1
                overlap+=int(normalized(msg) in hold)
    assert overlap==0
    info=dict(seed=i,salt=seed,prior=old,code=code(),alphabet=ALPHABET,lock=lock(),rows=list(ROWS),
        steps=STEPS,batch=BATCH,ticks=TICKS,population=len(pool),chapters=types.get("chapter",0),
        scenes=types.get("scene",0),distinct=len(used),most=max(used.values()),repeated=sum(used.values())-len(used),
        sources=signature(sorted(used.items())),eligible=sum(map(len,groups)),teacher=picks.hexdigest(),
        episodes=2*(count["long"]+count["short"]),counts=dict(count),row_hashes=[digest(row) for row in x],
        stream=digest(x),contrasts=digest(against),overlap=overlap,held=len(hold))
    return (x,against),info


def create(h,i,codec,supply,verify=False):
    data,cfg=generate(h,i,codec,supply)
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=False)
        for f,x in zip(("stream.u16","against.u16"),data,strict=True):
            with (p/f).open("xb") as out:
                out.write(x.tobytes())
        with (p/"settings.json").open("x",encoding="utf8") as out:
            json.dump(cfg,out,sort_keys=True)
    assert sha(p/"stream.u16")==cfg["stream"] and sha(p/"against.u16")==cfg["contrasts"]
    assert cfg==json.loads((p/"settings.json").read_bytes())
    print(i,cfg["distinct"],cfg["counts"].get("excluded",0),
          cfg["episodes"],cfg["overlap"],cfg["counts"],sha(p/"settings.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    path=args.h/"v2books/edition1/alphabet.json"
    assert sha(path)==ALPHABET
    codec=Tokenizer.from_file(str(path))
    supply=lessons.materials(codec)
    print("Pool",len(supply[1]),list(map(len,supply[2])),flush=True)
    for seed in args.i:
        create(args.h,seed,codec,supply,args.verify)
