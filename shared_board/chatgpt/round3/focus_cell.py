"""R3FOCUS. Coincidence of full words, with inhibition learnt without labels.

The 60 lexical floats in each R3MEP row now hold all nine lexical sites.
Five base-1024 fractional contacts encode all ten letters at one site.
The 9 gating values use only unlabelled practice strings. Six floats pad.
"""
from pathlib import Path
import sys
from collections import defaultdict
import time
import torch
from torch.nn import functional as F
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_model import (Editor,Answer,spelling,packed,SIGNALS,VALUE,ROWS,BANK)
from mep_exam import trained,load,OUT,HOME,checksum
from mep_world import sequence,WORDS,CHARS

CODE="R3FOCUS"
PARENTS={i:("R3MEP" if i<=3 else "R3FRESH") for i in range(1,9)}
CACHE={}


def discover(sentences):
    # Practice without images, action labels, verb annotations, or grouping.
    # When two utterances differ only here, these contacts can stand for
    # one another. Repeated identical utterances carry no extra weight.
    z=sentences.numpy().reshape(-1,WORDS,CHARS)
    keys=(z.astype(np.int64)*(32**np.arange(CHARS))).sum(-1)
    distinct=np.unique(keys,axis=0)
    rivals=defaultdict(set)
    for j in range(WORDS):
        groups=defaultdict(set)
        for q in distinct.tolist():
            if q[j]:
                groups[tuple(q[:j]+q[j+1:])].add(q[j])
        for v in groups.values():
            for word in v:
                rivals[word].update(v-{word})
    terms=sorted(rivals)
    degree=[len(rivals[q]) for q in terms]
    top=max(degree)
    assert top>0
    return torch.tensor(terms+[2**55]),torch.tensor(degree+[top]).float()/top,len(distinct)


def acquire(tag):
    seed=int(tag[2:])
    change=tag[1] not in "AB"
    key=(seed,change)
    if key not in CACHE:
        n=4096 if seed<=3 else 8192
        start=time.perf_counter()
        tokens=sequence(seed,n,variable=change).text
        code,level,count=discover(tokens)
        seconds=time.perf_counter()-start
        CACHE[key]=(code,level,dict(seconds=seconds,sentences=count,vocabulary=len(code)-1,
                     degree=[round(float(s),6) for s in level[:-1]]))
    return CACHE[key]


class Focus(Editor):
    def connect(self,code,level,op):
        self.register_buffer("dictionary",code)
        self.register_buffer("level",level)
        self.register_buffer("digits",1024**torch.arange(5))
        self.variant=op
        return self

    def describe(self,word,frames):
        p=super().describe(word,frames)
        # Exactly reversible on the stated contract. Codes are integers
        # below 2**50, sites are multiples of 2**-10 in [0,1).
        k=packed(word)
        i=torch.searchsorted(self.dictionary,k)
        strength=torch.where(self.dictionary[i]==k,self.level[i],1.)
        if self.variant=="open":
            strength=torch.ones_like(strength)
        gain=strength*k.ne(0)
        lanes=((k[...,None]//self.digits)%1024).float()/1024.
        bank=F.pad(torch.cat((lanes.flatten(-2),gain),-1),(0,6))
        # Diagnostic only. Exact isolation means there was one single
        # largest lexical current. Ties have no isolated spelling.
        top=gain.amax(-1,keepdim=True)
        live=(gain==top)&(top>0)
        single=live&live.sum(-1,keepdim=True).eq(1)
        solo=(p.literal*single[...,None]).sum(-2)
        return p._replace(literal=bank,word=solo)

    def row(self,p):
        return torch.cat((p.literal,p.icon,p.effect,p.write[...,None].float()),-1)

    def lexical(self,bank):
        lanes=bank[...,:45].unflatten(-1,(9,5))
        return ((lanes*1024.).long()*self.digits).sum(-1),bank[...,45:54]

    def overlap(self,current,memory,occupied):
        x,g=self.lexical(current)
        y,h=self.lexical(memory)
        # Compare each whole word at every location with each previous
        # contact. A word present on all rows cannot distinguish them if
        # another active query word occurs on only some of the rows.
        match=x[:,:,:,None,None]==y[:,None,None,:,:]
        excite=torch.where(match,h[:,None,None,:,:],0.).amax(-1)*g[...,None]
        if self.variant!="plain":
            seen=(excite>0).sum(-1)
            all_rows=seen.eq(occupied.sum(-1,keepdim=True))
            useful=(seen.gt(0)&~all_rows).any(-1,keepdim=True)
            excite=excite.masked_fill((all_rows&useful)[...,None],0.)
        return excite.amax(-2)

    def answer(self,q,memory):
        k,c,v,live=memory.split((SIGNALS,64,VALUE,1),-1)
        similar=self.overlap(q.literal,k,live.transpose(-2,-1))
        place=(q.icon @ c.transpose(-2,-1)).clamp(0.,1.)
        a=similar.pow(12)*place.pow(8)*live.transpose(-2,-1)
        w=a/a.sum(-1,keepdim=True).clamp_min(.4)
        retrieved=w @ v
        h=torch.cat((retrieved,a.amax(-1,keepdim=True),q.summary,q.icon),-1)
        thought=self.body(h).tanh()
        return Answer(self.drive(thought),thought,w)


def build(tag,op="full"):
    seed=int(tag[2:])
    archive=PARENTS[seed]
    net=trained(tag,archive,Focus)
    code,level,proof=acquire(tag)
    net.connect(code,level,op)
    return net,proof
