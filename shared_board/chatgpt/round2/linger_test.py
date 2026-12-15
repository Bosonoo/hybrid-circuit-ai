"""CAD. Fresh unseen symbols. Both clues must influence the whole group."""
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import itertools
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import PAIRS, BITS, HALF, ORDERS, sensory, timeline, challenge
from cascade_fit import clock,feedhash,ORDER
from cascade_test import endpoint,WORK,save_json,symbols
from pulse_pair import choices,cases
from linger_data import VERSIONS

PANELS = ("S","0","1","4","12","24","I","F")
ALL = np.array(list(itertools.permutations(range(4))),dtype=np.int64)
BASE = 680143


def number(bits):
    return bits.astype(np.int64) @ (1<<np.arange(BITS,dtype=np.int64))


def used():
    archive = set()
    for seed in (1,2,3):
        for t in (challenge(seed,"S"),challenge(seed,"I"),cases(seed,"1")):
            previous = t.x[:t.start,:,:BITS]
            ids = number(previous[np.any(previous!=0,axis=2)]>0)
            archive.update(ids.tolist())
    return archive


@lru_cache(None)
def bank():
    # Use the first eligible draws in the seeded order. Exclude even
    # identifiers and any key from CA1/CAB on any seed, plus repeats
    # across these fresh stories and seeds. All gap tests share stories.
    avoid = used()
    result = {}
    for seed in (1,2,3):
        r = np.random.default_rng([BASE,seed,1])
        kept = []
        while len(kept)<PAIRS:
            n = PAIRS
            h = choices(r,n)
            grid = np.concatenate((h[:,[0,0,1,1]],h[:,[2,3,2,3]]),axis=2)
            extra = r.integers(2,size=(n,1,BITS),dtype=np.int8)
            extra[:,:,-1] = (1+extra[:,:,:-1].sum(2))%2
            full = np.concatenate((grid,extra),axis=1)
            assert np.all(full.sum(2)%2==1)
            fresh = ((grid[:,:,:HALF]!=extra[:,:,:HALF]).any(-1).all(1) &
                     (grid[:,:,HALF:]!=extra[:,:,HALF:]).any(-1).all(1))
            for i,ids in enumerate(number(full)):
                names = set(ids.tolist())
                if len(names)!=5 or avoid.intersection(names) or not fresh[i]:
                    continue
                avoid.update(names)
                kept.append(full[i].copy())
                if len(kept)==PAIRS:
                    break
        result[seed] = np.stack(kept)
    return result


@lru_cache(None)
def new(seed,panel):
    assert panel in PANELS
    if panel=="S":
        return challenge(seed,panel)
    keys = bank()[seed]
    r = np.random.default_rng([BASE,seed,2])
    n = PAIRS
    w = 4 if panel=="F" else 3
    c = ORDERS[r.permutation(n)%6]
    perm = ORDERS[r.permutation(n)%6]
    if w==4:
        # Square opposite corners can agree, horizontal/vertical cannot.
        flip = (r.permutation(n)%2)==1
        c = c[:,[0,1,2,0]]
        c[flip] = c[flip][:,[1,0,3,2]]
        perm = ALL[r.permutation(n)%24]
    facts = sensory(keys[:,:w],c)[np.arange(n)[:,None],perm]
    gap = 4 if panel=="I" else 1 if panel=="F" else int(panel)
    item = timeline(np.repeat(facts,w,axis=0),keys[:,:w,:].reshape(-1,BITS),
                    c.reshape(-1),(1,2,2),True,gap)
    if w==4:
        # One additional statement after two quiet ticks. Keep both the
        # two silent steps before the question and its gap equal to CAB.
        x = np.zeros((len(item.x)+3,)+item.x.shape[1:],dtype=item.x.dtype)
        x[:item.start] = item.x[:item.start]
        x[item.start] = np.repeat(facts[:,3],4,axis=0)
        x[item.start+3:] = item.x[item.start:]
        item.x = x
        item.start += 3
        item.end += 3
    if panel=="I":
        extra = sensory(keys[:,4:5],r.integers(3,size=(n,1)))[:,0]
        item.x[item.start+2] = np.repeat(extra,w,axis=0)
    return item


def verify():
    avoid = used()
    for seed in (1,2,3):
        b = bank()[seed]
        ids = set(number(b).ravel().tolist())
        assert len(ids)==PAIRS*5 and not avoid.intersection(ids)
        avoid.update(ids)
        for q in PANELS[1:]:
            item = new(seed,q)
            w = 4 if q=="F" else 3
            x = item.x.reshape(len(item.x),PAIRS,w,-1)
            y = item.y.reshape(PAIRS,w)
            norm = np.linalg.norm(x,axis=-1)
            assert np.all((norm==0) | np.isclose(norm,1.))
            assert (x[:item.start]==x[:item.start,:,:1]).all()
            assert (x[item.start: item.end,:,0]==x[item.start:item.end,:,1]).all()
            assert (x[item.end:,:,0]==x[item.end:,:,2]).all()
            f = x[[0,2,5,8] if w==4 else [0,2,5]]
            ask = x[[item.start,item.end]].sum(0)[:,:,:BITS]
            same = (np.sign(f[:,:,:,:BITS])==np.sign(ask)).all(-1)
            assert np.all(same.sum(0)==1)
            assert (y==(same*f[:,:,:,BITS:].argmax(-1)).sum(0)).all()
            assert (y[:,0]!=y[:,1]).all() and (y[:,0]!=y[:,2]).all()
            if w==4:
                assert (y[:,3]!=y[:,1]).all() and (y[:,3]!=y[:,2]).all()
            else:
                assert all(np.sum(np.all(y==p,axis=1))==PAIRS//6 for p in ORDERS)
            for col in range(w):
                assert np.all(np.bincount(same.argmax(0)[:,col])==PAIRS//w)
            assert (norm[:,0,0]>0).sum()==w+2+int(q=="I")
            if q=="I":
                diff = (item.x!=new(seed,"4").x).any((1,2))
                assert np.nonzero(diff)[0].tolist()==[item.start+2]
    print("All fresh stimuli validated. New identifiers:",PAIRS*5*3)


@torch.no_grad()
def observe(net,t):
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    preds = []
    p = net.physical()
    for i in range(0,len(t.y),96):
        x = torch.from_numpy(t.x[:t.end+4,i:i+96])
        s = net.zero(x[0])
        for e in net.drive(x):
            s = net.step(s,e,p)
        out = net.read(s,p)
        if i==0:
            torch.testing.assert_close(out,net(x),atol=.0004,rtol=.0004)
        preds.append(out.argmax(1))
    return dict(inputs=h.hexdigest(),gold=symbols(t.y),answer=symbols(torch.cat(preds)))


def collect(name,tag):
    net,m = endpoint(name,"cpu",tag)
    seed = int(name[1])
    rows = {p:observe(net,new(seed,p)) for p in PANELS}
    save_json(WORK/f"CAD_{tag}_{name}_result.json",dict(meta=m,rows=rows))
    print(clock(),tag,name,"fresh recorded")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version",choices=("check",)+VERSIONS)
    p.add_argument("names",nargs="*")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.version=="check":
        verify()
    else:
        for n in a.names or ORDER:
            assert n in ORDER
            collect(n,a.version)
