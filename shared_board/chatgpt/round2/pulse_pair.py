"""CAB. Two halves that cannot be solved independently, on frozen CA1 models."""
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import HALF, BITS, PAIRS, ORDERS, sensory, timeline, DECODE
from cascade_fit import STEPS, ORDER, feedhash, clock
from cascade_model import make
from cascade_test import WORK, save_json, load_json, endpoint, symbols, tail

GAPS = ("one", "0", "1", "4", "12")


def choices(rng, n):
    z = rng.integers(2,size=(n,4,HALF),dtype=np.int8)
    parity = rng.integers(2,size=(n,1),dtype=np.int8)
    desired = np.concatenate((parity, parity, 1-parity, 1-parity),axis=1)
    z[:,:,-1] = (z[:,:,:-1].sum(2)+desired)%2
    bad = (z[:,0]==z[:,1]).all(1) | (z[:,2]==z[:,3]).all(1)
    if bad.any():
        z[bad] = choices(rng,int(bad.sum()))
    return z


def cases(seed,gap):
    assert gap in GAPS
    r = np.random.default_rng([921023, seed])
    n = PAIRS
    halves = choices(r,n)
    keys = np.concatenate((halves[:,[0,0,1]],halves[:,[2,3,2]]),axis=2)
    assert (keys.sum(2)%2==1).all()
    assert ((keys[:,0,:HALF]!=keys[:,2,:HALF]).any(1)
            & (keys[:,0,HALF:]!=keys[:,1,HALF:]).any(1)).all()
    colour = ORDERS[r.permutation(n)%6]
    order = ORDERS[r.permutation(n)%6]
    pulses = sensory(keys,colour)[np.arange(n)[:,None],order]
    split = gap!="one"
    return timeline(np.repeat(pulses,3,axis=0),keys.reshape(-1,BITS),colour.reshape(-1),
                    (1,2,2),split,int(gap) if split else 0)


def verify():
    for seed in (1,2,3):
        for gap in GAPS:
            a = cases(seed,gap)
            norm = np.linalg.norm(a.x,axis=-1)
            assert np.all(np.isclose(norm,1.) | (norm==0))
            facts = a.x[[0,2,5]].reshape(3,PAIRS,3,-1)
            assert np.array_equal(facts[:,:,0],facts[:,:,1])
            assert np.array_equal(facts[:,:,0],facts[:,:,2])
            q = a.x[a.start:].sum(0).reshape(PAIRS,3,-1)
            match = ((facts[:,:,:,:BITS]>0)==(q[:,:,:BITS]>0)).all(-1)
            assert (match.sum(0)==1).all()
            assert np.bincount(match.argmax(0).ravel()).tolist()==[PAIRS]*3
            assert np.array_equal((match*facts[:,:,:,BITS:].argmax(-1)).sum(0).ravel(),a.y)
            if gap!="one":
                x = a.x.reshape(len(a.x),PAIRS,3,-1)
                assert np.array_equal(x[:a.end,:,0],x[:a.end,:,1])
                assert np.array_equal(x[a.end:,:,0],x[a.end:,:,2])
                assert ((x[a.end,:,0]!=x[a.end,:,1]).any(-1)).all()
                assert ((x[a.start,:,0]!=x[a.start,:,2]).any(-1)).all()
    print("Three seeds, disjoint keys, balanced positions, shared prefixes and suffixes checked.")


def scramble(state,order,mode):
    return tuple(z[order] if z is not None and mode in ("whole",k) else z
                 for k,z in zip(("nodes","links"),state,strict=True))


@torch.no_grad()
def run(net, trial, gap, device):
    p = net.physical()
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,trial)
    outputs = {}
    for i in range(0,len(trial.y),96):
        x = torch.from_numpy(trial.x[:,i:i+96]).to(device)
        xs = net.drive(x)
        state = net.zero(x[0])
        for e in xs[:trial.end]:
            state = net.step(state,e,p)
        remain = xs[trial.end:]
        def record(label,s):
            y = tail(net,p,s,remain)
            outputs.setdefault(label,[]).append(y.argmax(-1))
            return y
        raw = record("full",state)
        if i==0:
            torch.testing.assert_close(raw,net(x),atol=.0004,rtol=.0004)
        if gap!="one":
            idx = torch.arange(len(x[0]),device=device).reshape(-1,3)
            flip = idx[:,[2,1,0]].flatten()
            same = idx[:,[1,0,2]].flatten()
            for mode in ("nodes","links","whole"):
                if mode=="links" and state[1] is None:
                    continue
                record(mode,scramble(state,flip,mode))
            record("clear",net.zero(x[0]))
            record("same",scramble(state,same,"whole"))
    return dict(inputs=h.hexdigest(), gold=symbols(trial.y),
                answer={k:symbols(torch.cat(v).cpu()) for k,v in outputs.items()})


def observe(name,device,tag="CA1",factory=make,steps=STEPS):
    net,m = endpoint(name,device,tag,factory,steps)
    seed = int(name[1])
    print(clock(),tag,name,"start")
    panels = {g:run(net,cases(seed,g),g,device) for g in GAPS}
    save_json(WORK/f"CAB_{tag}_{name}_result.json",dict(meta=m,panels=panels))
    print(clock(),tag,name,"saved")


if __name__=="__main__":
    pr = argparse.ArgumentParser()
    pr.add_argument("names",nargs="+",choices=["check"]+ORDER)
    pr.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    opt = pr.parse_args()
    torch.set_num_threads(1)
    if opt.names==["check"]:
        verify()
    else:
        for n in opt.names:
            observe(n,opt.device)
