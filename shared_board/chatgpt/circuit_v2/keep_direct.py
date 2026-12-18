"""Capacity and usage controls. Privileged spelling, colour and write roles.

No control in this file certifies an image, approval, click or cold visit.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import alias_memory as binding
import alias_school as school
from analog import Analog,parts,different
import assembly
import checkpoint as ck
from chipview import Hush
from paper_window import Pad
from trainer import now
import twin
from visit_full import fp
from weave import replay

ORIGIN=15011351
DEPTHS=(8,16,32,34,40,41,64)
CAP=64
COUNT=128


def distributed(w,keys):
    n,m,d=keys.shape
    repeat=w[:,None].expand(-1,m,-1,-1).flatten(0,1)
    p,colour,_,_=binding.inspect(repeat,keys.reshape(-1,d))
    return p.reshape(n,m),colour.reshape(n,m,3)


def deck(net):
    pad=Pad("cpu")
    names=school.invented(ORIGIN,COUNT*CAP,"stress")
    rng=np.random.default_rng(ORIGIN+911)
    assert len(set(names))==COUNT*CAP
    rgb=torch.from_numpy(school.ui.colour.SWATCH.copy()).float()/255.
    labels=rng.integers(0,len(rgb),(COUNT,CAP))
    # Force each correction and the unrelated second binding to differ.
    labels[:,1]=(labels[:,0]+5)%len(rgb)
    before=(labels[:,0]+2)%len(rgb)
    x=replay(net,pad,names)
    key=twin.contacts(x).view(COUNT,CAP,-1)
    return key,rgb[labels],rgb[before]


def experiment(keys,colours,original,field,behaviour):
    distributed_arm=field is None
    keys=keys[:,:,:24] if distributed_arm else keys
    w=keys.new_zeros(COUNT,24,90)
    yes=torch.ones(COUNT,1,dtype=torch.bool)
    no=~yes
    samples=[]
    touches=0
    def write(w,key,rgb):
        if distributed_arm:
            return binding.association(w,key,rgb,yes)
        return field.acquire(w,key,rgb,yes,no)
    for i in range(CAP):
        w=write(w,keys[:,i],original if i==0 else colours[:,i])
        if i==1:
            w=write(w,keys[:,0],colours[:,0])
        if (i+1)%8==0 and behaviour!="no_read":
            for who in (0,1):
                if distributed_arm:
                    continue
                after=field.acquire(w,keys[:,who],original,no,yes if behaviour=="allowed" else no)
                content,refresh=different(field,w,after)
                assert not content.any()
                if behaviour=="denied":
                    assert torch.equal(after,w)
                touches+=int(refresh.sum())
                w=after
        depth=i+1
        if depth not in DEPTHS:
            continue
        if distributed_arm:
            found,light=distributed(w,keys)
        else:
            hit,light,_,_=field.many(w,keys)
            found=hit[:,:,0]
        close=(light-colours).norm(dim=2)<=.10
        hit=found&close
        stale=found[:,0]&((light[:,0]-original).norm(dim=1)<=.10)
        samples.append(dict(depth=depth,n=COUNT*depth,
            right=int(hit[:,:depth].sum()),missing=int((~found[:,:depth]).sum()),
            wrong=int((found[:,:depth]&~close[:,:depth]).sum()),stale=int(stale.sum()),
            first=int(hit[:,0].sum()),second=int(hit[:,1].sum()),both=int(hit[:,:2].all(1).sum()),
            unlearned=COUNT*(CAP-depth),false=int(found[:,depth:].sum()),touches=touches))
    return samples


@torch.no_grad()
def run(a):
    net,_=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Hush
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),origin=ORIGIN,
              width=CAP,groups=COUNT,device="cpu",privileged=True,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    key,rgb,before=deck(net)
    affinity=twin.rate(key[:,:,None],key[:,None])
    collisions=int((affinity>=.95).sum()-COUNT*CAP)
    scores=[]
    for arm,field in (("distributed",None),("twin16",net.field),
                      ("analog16",Analog(16)),("analog40",Analog(40))):
        for exposure in ("no_read","allowed","denied"):
            stats=experiment(key,rgb,before,field,exposure)
            scores.extend(dict(arm=arm,exposure=exposure,**s) for s in stats)
            print(arm,exposure,[(x["depth"],x["both"],x["right"]) for x in stats],flush=True)
    ck.record(folder/"keep_direct.json",dict(**info,rows=scores,collisions=collisions))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
