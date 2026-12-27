"""Build the three BRIAR teaching streams from local verified inputs.

No external examples, author choices, old exam answers or intermediate state
are sent away. Only counts, configuration and hashes belong in public tables.
"""
from pathlib import Path
import sys
import re
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_cases as c
import campfire_cases as fire
import waybill_deck as prev
from waybill_deck import b
from tokenizers import Tokenizer

EXAM = "58021f785fe26284f32f9b87463fc47222f0b3b324118c977012bbca5c8408cb"
FILES = ("briar_cases","briar_deck","briar_scenes","briar_prose","waybill_deck",
         "worldschool_balance","worldschool_material","campfire_cases")


def code():
    return {n:b.digest(Path(__file__).with_name(n+".py")) for n in FILES}


def audit(home,ids):
    assert c.audit() == EXAM
    held = set()
    for group in [fire.rows(0),fire.rows(1)] + [c.panel(x, lead) for lead in (True,False) for x in (0,1)]:
        for item in group:
            for branch in ("story","discuss"):
                for line in item[branch]:
                    ids(line)
                    held.add(normal(line))
    return held


def normal(line):
    return " ".join(re.findall(r"[a-z]+",line.lower()))


def reserved(turns,held):
    assert all(normal(q) not in held for q,_ in turns)


def record(turns, t, event, ids, tok, held):
    reserved(turns,held)
    a,z,_ = b.dialogue(turns,ids)
    words = turns[t][1]
    start = words.index(event)
    assert start > 0 and words.count(event)==1
    encoding = tok.encode(words)
    text = tuple(k+8 for k in encoding.ids)
    a0,_,_ = b.dialogue(turns[:t+1],ids)
    begin = len(a0)-len(text)-2
    finish = begin + len(text)
    assert a[begin]==2 and a[finish+1]==3 and z[finish]==3 and tuple(z[begin:finish])==text
    score = (np.asarray(z)!=-100).astype(np.int16)
    score[begin:finish+1]=0
    ticks = [begin+i for i,(u,v) in enumerate(encoding.offsets)
             if v>start and u<start+len(event)]
    assert ticks==list(range(ticks[0],ticks[-1]+1))
    span = tok.decode([z[j]-8 for j in ticks])
    assert event in span and ticks[-1] < finish
    score[ticks]=1
    assert all(z[j]!=-100 for j in np.flatnonzero(score))
    return a,z,score,ticks[0],begin,finish


def build(home,i):
    assert i in (1,2,3)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    held=audit(home,ids)
    ox,oy,previous=prev.old(home,i)
    # Old practice only. Screen complete user prompts and prevent any
    # novel plot, rare guest or held question from entering through rehearsal.
    dropped=[]
    take=[]
    rare={n.lower() for q in c.s.GUESTS for n in q}
    for j in range(len(ox)):
        nope=False
        for v in ox[j]:
            parts=[]
            for u in v:
                if u>=8:
                    parts.append(int(u)-8)
                elif parts:
                    val=normal(tok.decode(parts))
                    if val in held or rare & set(val.split()):
                        nope=True
                    parts.clear()
            assert not parts
        (dropped if nope else take).append(j)
    assert len(take)>=500
    n=c.STEPS
    x=np.zeros((n,4,c.WIDTH),dtype="<i2")
    y=np.full_like(x,-100)
    e=np.zeros_like(x)
    stats=[]
    shorts=0
    short_size=[]
    for j in range(n):
        # Lane 3 reuses earlier practice, cycling complete pairs.
        for v in range(2):
            row=take[(2*j+v)%len(take)]
            here=slice(v*512,(v+1)*512)
            x[j,3,here]=ox[row].reshape(-1)
            y[j,3,here]=oy[row].reshape(-1)
        for k,(turns,t,event,child,frame) in enumerate(c.pair(i,j)):
            a,z,focus,first,begin,finish=record(turns,t,event,ids,tok,held)
            assert len(a) <= c.WIDTH, (i,j,k,len(a))
            x[j,k,:len(a)]=a
            y[j,k,:len(a)]=z
            e[j,k,:len(a)]=focus
            stats.append((j,k,len(a),first,begin,finish,frame,t,finish-begin))
        offset=0
        for task in c.briefs(i,j):
            reserved(task,held)
            a,z,_=b.dialogue(task,ids)
            assert offset+len(a)<=c.WIDTH
            x[j,2,offset:offset+len(a)]=a
            y[j,2,offset:offset+len(a)]=z
            offset+=len(a)
            shorts+=1
        short_size.append(offset)
    assert np.all((x[:,:,0]==0)&(x[:,:,1]==1))
    assert x.min()==0 and x.max()<4096 and y.max()<4096
    assert np.all((y>=0).sum(-1)>0) and not ((y<0)&(e>0)).any()
    assert np.all((y<0) | (y==np.roll(x,-1,axis=-1)))
    assert shorts==5*n and e[:,2:].sum()==0
    mat=np.asarray(stats,dtype="<i4")
    msg=dict(seed=i, steps=n, width=c.WIDTH, alphabet=b.ALPHABET, exam=EXAM,
             practice=c.check_practice(i), x=b.dh(x.tobytes()), y=b.dh(y.tobytes()),
             e=b.dh(e.tobytes()), stats=b.dh(mat.tobytes()), source=code(), old=previous,
             dropped=len(dropped), rehearsal=b.seal(take), short=shorts,longest_short=max(short_size),
             sizes=(y>=0).sum((0,2)).tolist(), marks=int(e.sum()), latest=int(mat[:,3].max()),
             max_length=int(mat[:,2].max()), min_length=int(mat[:,2].min()),
             across=int((mat[:,3]>=256).sum()), twice=int((mat[:,3]>=512).sum()),
             unled=int((mat[:,7]==0).sum()), longest_story=int(mat[:,8].max()))
    return json.loads(json.dumps(msg)), x,y,e


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for seed in map(int,sys.argv[2:]):
        desc,_,_,_=build(Path(sys.argv[1]),seed)
        print("BRIAR",seed,b.seal(desc),{k:desc[k] for k in (
            "practice","sizes","dropped","max_length","longest_short","longest_story","across","twice")},flush=True)
