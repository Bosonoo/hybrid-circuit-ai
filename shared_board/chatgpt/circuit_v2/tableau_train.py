"""New teaching is a single three-letter answer after a movie.

The trainer can cache the exactly repeated pixel patches, glyphs and
questions. Evaluation always runs on the full changing RGB image.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_cell import align
from postmark_mount import load
from tableau_world import (STEPS,BATCH,OBJECTS,SEAL,BLANK,LIMIT,PRACTICE,HELD,groups,sprite,
                           atlas,stamp,prompt)
from tableau_cell import Slate,blocks,letters
from parcel_world import optical,answers


def save(p,doc):
    tmp=p.with_suffix(".pending")
    with tmp.open("x") as f:
        json.dump(doc,f,sort_keys=True,allow_nan=False)
    assert not p.exists()
    tmp.rename(p)


def sources():
    return {k:sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()
            for k in ("tableau_cell","tableau_world","tableau_train","keyway_cell","keywayr_cell",
                      "keyway_world","parcel_route","parcel_cell","parcel_world","porthole_cell")}


def slug(form,clock,seed):
    assert form in ("GP4","PD4") and seed in (1,2,3)
    return form.lower()+("clock" if clock else "tied")+str(seed)


def datasets():
    # A compact index for all image patches is enumerated to check the
    # practice sampler. The actor receives only the grayscale evidence.
    a=np.stack([sprite(k,i) for k in range(8) for i in range(36)])
    table=blocks(np.concatenate((a,np.full((1,48,48),255,np.uint8)),0))
    question=np.empty((8,2,5,14,10),np.uint8)
    for k in range(8):
        for j in range(2):
            for role in range(5):
                q=prompt(dict(shapes=[k]*3,forms=[j]*5),role)
                question[k,j,role]=optical(q)
    assert set(PRACTICE).isdisjoint(HELD)
    return table,answers(PRACTICE).astype(np.int16),question


def check_alphabet(root):
    shapes,sha=atlas(root)
    lens,receipt=load(root/"v2keywaylens","lines")
    for known in shapes[:2]:
        assert np.array_equal(align(lens["light"],255-known),np.arange(95))
    return sha,receipt["weights"]


class Lessons:
    def __init__(self,arrays,seed):
        self.art,self.labels,self.queries=arrays
        self.rng=np.random.default_rng(SEAL+100*seed)
        self.fingerprint=sha256()
        self.n=0

    def next(self,n=BATCH):
        rng=self.rng
        # Five different people, two distinct moving objects from the
        # first six, and an unmoving object from the last six.
        chosen=rng.choice(len(self.labels),n*5,replace=False).reshape(n,5)
        names=self.labels[chosen]
        objs=np.empty((n,3),int)
        objs[:,:2]=rng.random((n,6)).argsort(1)[:,:2]
        quiet=rng.random((n,6))
        quiet[(objs[:,:2,None]==np.arange(2,8)).any(1)]=2.
        objs[:,2]=quiet.argmin(1)+2
        assert np.all(np.diff(np.sort(objs,axis=1),axis=1)>0)
        code=objs*36+rng.integers(0,36,size=(n,3))
        order=rng.random((n,5)).argsort(1)
        ids=np.full((n,2,5),288,dtype=int)
        batch=np.arange(n)
        for k in range(2):
            ids[batch,k,order[:,k]]=code[:,0]
            ids[batch,k,order[:,2+k]]=code[:,1]
            ids[batch,k,order[:,4]]=code[:,2]
        role=rng.integers(0,5,size=n)
        form=rng.integers(0,2,size=n)
        spoken=self.queries[objs[batch,role//2],form,role]
        gold=names[batch,order[batch,role]]
        # Hash indices with the raster and spelling table hashes attached
        # in the manifest. No hidden input is given to forward().
        for x in (chosen,ids,spoken,gold):
            self.fingerprint.update(x.astype("<i2").tobytes())
        self.n+=n
        return tuple(torch.from_numpy(x) for x in (self.art[ids],names,spoken,gold))


def load_actor(root,form,seed,clock):
    d=root/("v2tableau"+slug(form,clock,seed))
    receipt=json.loads((d/"fit.json").read_bytes())
    assert receipt["code"]==sources() and receipt["seed"]==seed and receipt["form"]==form
    assert receipt["clock"]==clock and receipt["worlds"]==stamp(list(groups()))
    model=Slate(root,form,seed,clock)
    assert model.proof==receipt["prior"]
    file=d/"light.npz"
    assert sha256(file.read_bytes()).hexdigest()==receipt["sha256"]
    with np.load(file,allow_pickle=False) as packet:
        model.eye.load_state_dict({k:torch.from_numpy(v) for k,v in packet.items()},strict=True)
    return model.eval().requires_grad_(False),receipt


def train(root,form,seed,clock):
    key=slug(form,clock,seed)
    folder=root/("v2tableau"+key)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(973201+seed)
    lettering,lens=check_alphabet(root)
    model=Slate(root,form,seed,clock)
    opt=torch.optim.Adam(model.eye.parameters(),lr=.003)
    arrays=datasets()
    school=Lessons(arrays,seed)
    src=dict(form=form,seed=seed,clock=clock,prior=model.proof,alphabet=lettering,lens=lens,
             surfaces=[sha256(x.tobytes()).hexdigest() for x in arrays],code=sources(),
             weights=sum(t.numel() for t in model.eye.parameters()),
             inherited=sum(t.numel() for t in model.core.parameters()),
             steps=STEPS,batch=BATCH,clip=1.,lr=.003,optim="Adam",worlds=stamp(list(groups())),
             fit_seed=973201+seed,world_seed=SEAL+100*seed,blank=BLANK,limit=LIMIT)
    folder.mkdir()
    save(folder/"settings.json",src)
    t=time.perf_counter()
    stats=[]
    window=[]
    for i in range(1,STEPS+1):
        x,people,line,gold=school.next()
        opt.zero_grad(set_to_none=True)
        y=model(x,people,line)
        loss=F.cross_entropy(y.flatten(0,1),gold.flatten().long())
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(model.eye.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        good=(y.detach().argmax(-1)==gold).all(1)
        window.append((float(loss.detach()),float(mag),int(good.sum())))
        if i in (1,10,25,50) or i%100==0:
            a=np.array(window)
            point=dict(step=i,n=len(a),loss=a[:,0].mean(),norm=a[:,1].mean(),
                       correct=int(a[:,2].sum()),seconds=time.perf_counter()-t)
            stats.append(point)
            window=[]
            print(key,i,round(point["loss"],4),point["correct"],round(point["seconds"],2),flush=True)
    assert not any(p.grad is not None for p in model.core.parameters())
    file=folder/"light.npz"
    with file.open("xb") as f:
        np.savez(f,**{k:v.detach().numpy() for k,v in model.eye.state_dict().items()})
    save(folder/"fit.json",dict(**src,curve=stats,practice=school.fingerprint.hexdigest(),
          sha256=sha256(file.read_bytes()).hexdigest(),examples=school.n))


def arguments():
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=("PD4","GP4"))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--tied",action="store_true")
    a=cli.parse_args()
    return a.root,a.family,a.seed,not a.tied


if __name__=="__main__":
    train(*arguments())
