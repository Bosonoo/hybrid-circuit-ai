"""R3FOLIO. Paired histories head to one altered answer and leave the rest alone."""
from pathlib import Path
import random
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from folio_words import (ORDINARY,FRESH,INKS,SILENT,UNKNOWN,PEOPLE,WORK,held,rectangle,
              language,text,vocab,lexicon,symbols,Batch)
from glyph_words import digest

PAIRS=64
N=2*PAIRS
SALTS=(838363,394819)
STYLES=("ordinary","cross","different","sixteen","deep")
LAWS=("ordinary","cut","exchange","all","winner","echo","permute")


def task_width(style):
    return 16 if style in ("sixteen","deep") else 4


def setting(style,j,r):
    if style=="ordinary":
        keys=rectangle(r)
        r.shuffle(keys)
        return keys
    # Each of the 16 combinations excluded from practice is the subject
    # of exactly four paired edits per deck. Includes my/your reversals.
    owner=(j//2)%8
    other=owner^1
    use=owner//2*2+(j%2)
    group=[(owner,use),(other,use),(owner,use^1),(other,use^1)]
    if task_width(style)>4:
        rest=[a for a in np.ndindex(8,8) if held(a) and a not in group]
        r.shuffle(rest)
        group.extend(rest)
    assert all(held(a) for a in group)
    return group


class Tape(NamedTuple):
    batch:Batch
    claim:torch.Tensor
    asks:torch.Tensor
    phases:torch.Tensor
    facts:torch.Tensor
    initial:torch.Tensor


class Cases:
    def __init__(self,salt,style,n=PAIRS):
        self.salt,self.style=salt,style
        r=random.Random(39877+salt)
        v=random.Random(42899+salt)
        u=random.Random(61547+salt)
        used=set(vocab())
        forms=FRESH if style in ("different","deep") else ORDINARY
        count=task_width(style)
        both=[[],[]]
        self.scenes=[]
        for j in range(n):
            owners=setting(style,j,r)
            labels=lexicon(u,used,True)
            photo=symbols(v,True)
            y=r.sample(range(INKS),INKS)
            initial=[y[k%4] for k in range(count)]
            r.shuffle(initial)
            target=[b for b in y if b!=initial[0]][:2]
            assert len(set(target+[initial[0]]))==3
            self.scenes.append((owners,labels,target))
            rows=[]
            def add(i,kind,values=None,phase=0):
                form=r.choice(forms[kind])
                rows.append((i,kind,form,values,phase))
            def shuffle():
                return r.sample(range(count),count)
            def deny(i):
                wrong=r.choice([x for x in y if x!=initial[i] and (i or x not in target)])
                add(i,1,(wrong,wrong))
            add(0,2,phase=1)
            for i in shuffle():
                add(i,0,(initial[i],initial[i]))
            for i in shuffle():
                add(i,2,phase=2)
            deny(0)
            add(0,2,phase=3)
            add(0,0,target)
            # A quote or a hypothetical about the stale alternative.
            add(0,1,(initial[0],initial[0]))
            for _ in range(6 if count==4 else 32):
                deny(r.randrange(count))
            for i in shuffle():
                add(i,2,phase=4)
            for side in range(2):
                lines=[]
                answer=[]
                facts={}
                claim,ask,phase,key=[],[],[],[]
                for i,kind,fmt,b,stage in rows:
                    value=b[side] if b is not None else None
                    q=text(fmt,owners[i],labels[value] if value is not None else "")
                    lines.append(q)
                    if kind==0:
                        facts[i]=value
                    answer.append(facts.get(i,UNKNOWN) if kind==2 else SILENT)
                    claim.append(kind==0)
                    ask.append(kind==2)
                    phase.append(stage)
                    key.append(i)
                code,hit=language(lines,labels)
                both[side].append((code,hit,photo,answer,claim,ask,phase,key,initial))
        raw=tuple(torch.from_numpy(np.asarray(c)) for c in zip(*(both[0]+both[1]),strict=True))
        self.tape=Tape(Batch(*raw[:4]),*raw[4:])
        self.stamp=digest(*raw)
        # Changing one single correction is the sole causal difference.
        assert torch.equal(raw[0][:n],raw[0][n:]) and torch.equal(raw[2][:n],raw[2][n:])
        assert ((raw[1][:n]!=raw[1][n:]).sum((1,2))==1).all()
        assert ((raw[3][:n]!=raw[3][n:]).sum(1)==1).all()
        assert (raw[4].sum(1)==count+1).all()

    def labels(self):
        return self.tape.batch.target

    def segment(self,code):
        return self.tape.phases==code


if __name__=="__main__":
    torch.set_num_threads(1)
    for s in SALTS:
        for kind in STYLES:
            w=Cases(s,kind)
            print(s,kind,w.labels().shape,w.stamp)
