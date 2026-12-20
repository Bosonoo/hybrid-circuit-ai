"""A readout revision with paired and deliberately mispaired noun supervision."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tableau_train import (BATCH,STEPS,SEAL,BLANK,LIMIT,check_alphabet,Lessons,datasets,
                           sources,save,slug)
from tableau_world import groups,stamp,KIND,OBJECTS,HELD
from parcel_world import letter_codes
from tableaur_cell import Easel

FRESH=2419009
MODES=("free","paired","rotated")
SETS=("old","new")


def panels(which):
    if which=="old":
        yield from groups()
        return
    assert which=="new"
    rng=random.Random(FRESH)
    prior={p for d in groups() for p in d["people"]}
    deck=rng.sample(sorted(set(HELD)-prior),120)
    for k,condition in enumerate(KIND):
        for j in range(12):
            base=j+12*k
            moving=rng.sample([6,7] if k else range(6),2)
            quiet=(1-j%2) if k else rng.choice(sorted(set(range(2,8))-set(moving)))
            yield dict(group=j,condition=condition,people=deck[5*base:5*base+5],
                       order=rng.sample(range(5),5),shapes=moving+[quiet],
                       skins=rng.sample(range(36),3),scene=FRESH+2999*base,
                       face=1-(j//3)%2,frames=16+4*((j+2)%3),forms=[rng.randrange(2) for _ in range(5)],
                       first=5+rng.randrange(7),last=6+rng.randrange(7),drop=bool(j%2),
                       delay=16*((j//2)%2))


def decks():
    return {which:stamp(list(panels(which))) for which in SETS}


def code():
    return dict(**sources(),**{name:sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
                             for name in ("tableaur_cell","tableaur_train")})


def key(family,seed,version):
    assert version in MODES
    return slug(family,True,seed)+version


def captions():
    labels=np.zeros((8,14,10),np.uint8)
    for j,o in enumerate(OBJECTS):
        labels[j,0]=letter_codes(o)
    return torch.from_numpy(labels)


def fit_loss(score,mode):
    assert mode in MODES
    order=(torch.arange(8)+int(mode=="rotated"))%8
    a=score[:,order]/.075
    y=torch.arange(8)
    return .5*(F.cross_entropy(a,y)+F.cross_entropy(a.T,y))


FIRST="e7e3eb4b7088e290d6ae9c914bb1fa3a0fc940aebb7e2ae4892dd81b731fb655"


def expected(meta):
    now=code()
    if meta["code"]["tableaur_train"]==FIRST:
        assert (meta["form"],meta["seed"],meta["mode"])==("PD4",1,"free")
        receipt=Path(__file__).with_name("recipes")/("tableaur_train_"+FIRST[:16]+".txt")
        assert sha256(receipt.read_bytes()).hexdigest()==FIRST
        now["tableaur_train"]=FIRST
    return now


def verified(root,family,seed,version):
    folder=root/("v2tableaur"+key(family,seed,version))
    meta=json.loads((folder/"fit.json").read_bytes())
    assert meta["worlds"]==decks() and meta["code"]==expected(meta)
    assert meta["mode"]==version and meta["form"]==family and meta["seed"]==seed
    weights=folder/"views.npz"
    assert sha256(weights.read_bytes()).hexdigest()==meta["sha256"]
    actor=Easel(root,family,seed)
    assert actor.proof==meta["prior"]
    with np.load(weights,allow_pickle=False) as packet:
        for name in ("eye","contact"):
            items={k.split(".",1)[1]:torch.from_numpy(v) for k,v in packet.items() if k.startswith(name+".")}
            getattr(actor,name).load_state_dict(items,strict=True)
    return actor.eval().requires_grad_(False),meta


def train(root,family,seed,version):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(973201+seed)
    archive=key(family,seed,version)
    folder=root/("v2tableaur"+archive)
    alphabet,lens=check_alphabet(root)
    m=Easel(root,family,seed)
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=.003)
    cache=datasets()
    school=Lessons(cache,seed)
    side=np.random.default_rng(FRESH+101*seed)
    n=captions()
    trace=sha256(n.numpy().tobytes())
    reference=json.loads((root/("v2tableau"+slug(family,True,seed))/"fit.json").read_bytes())
    initial=sha256(b"".join(v.detach().numpy().tobytes() for v in m.parameters())).hexdigest()
    base=dict(mode=version,form=family,seed=seed,prior=m.proof,alphabet=alphabet,lens=lens,
            surfaces=[sha256(x.tobytes()).hexdigest() for x in cache],code=code(),initial=initial,
            weights=sum(t.numel() for t in m.parameters() if t.requires_grad),
            inherited=sum(t.numel() for t in m.core.parameters()),
            steps=STEPS,batch=BATCH,clip=1.,lr=.003,optim="Adam",worlds=decks(),
            coupling=0. if version=="free" else .35,temperature=.075,
            fit_seed=973201+seed,world_seed=SEAL+100*seed,teaching=FRESH+101*seed,blank=BLANK,limit=LIMIT)
    assert all(base[k]==reference[k] for k in ("form","seed","prior","surfaces","world_seed","fit_seed","lens"))
    folder.mkdir()
    save(folder/"settings.json",base)
    start=time.perf_counter()
    curve=[]
    accum=[]
    for step in range(1,STEPS+1):
        x,p,q,gold=school.next()
        ids=36*np.arange(8)+side.integers(0,36,size=8)
        trace.update(ids.astype("<i2").tobytes())
        example=torch.from_numpy(cache[0][ids])
        opt.zero_grad(set_to_none=True)
        y=m(x,p,q)
        score=m.pairing(example,n)
        loss1=F.cross_entropy(y.flatten(0,1),gold.flatten().long())
        loss2=fit_loss(score,version)
        loss=loss1+base["coupling"]*loss2
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        guess=(y.detach().argmax(-1)==gold).all(1)
        same=(score.detach().argmax(-1)==torch.arange(8))
        accum.append([float(loss1.detach()),float(loss2.detach()),float(mag),int(guess.sum()),int(same.sum())])
        if step in (1,10,25,50) or step%100==0:
            a=np.array(accum)
            stats=dict(step=step,n=len(a),loss=float(a[:,0].mean()),paired=float(a[:,1].mean()),
                norm=float(a[:,2].mean()),correct=int(a[:,3].sum()),named=int(a[:,4].sum()),
                seconds=time.perf_counter()-start)
            curve.append(stats)
            accum=[]
            print(archive,step,round(stats["loss"],5),stats["correct"],stats["named"],round(stats["seconds"],2),flush=True)
    assert all(t.grad is None for t in m.core.parameters())
    assert school.fingerprint.hexdigest()==reference["practice"]
    path=folder/"views.npz"
    with path.open("xb") as f:
        np.savez(f,**{k:v.detach().numpy() for k,v in m.named_parameters() if v.requires_grad})
    digest=sha256(path.read_bytes()).hexdigest()
    save(folder/"fit.json",dict(**base,curve=curve,practice=school.fingerprint.hexdigest(),
         sha256=digest,examples=school.n,lesson_images=trace.hexdigest()))
    other,_=verified(root,family,seed,version)
    # Compare like with like. Requiring parameter gradients can change
    # numerical kernel selection even inside a torch.no_grad() block.
    assert all(torch.equal(a,b) for a,b in zip(m.state_dict().values(),other.state_dict().values(),strict=True))
    with torch.no_grad():
        assert torch.equal(m.eval().requires_grad_(False)(x,p,q),other(x,p,q))


def args():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("form",choices=("PD4","GP4"))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("mode",choices=MODES)
    a=p.parse_args()
    return a.root,a.form,a.seed,a.mode


if __name__=="__main__":
    train(*args())
