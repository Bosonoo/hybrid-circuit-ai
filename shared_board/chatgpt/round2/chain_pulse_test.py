"""CP1. Held identifiers, all switches, and the same continuations with exchanged state."""
from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_pulse_fit import story,keys,make,practice,setting,NAMES,STEPS,TAG,WAIT,HALF
from cascade_test import endpoint,save_json,feedhash,symbols,WORK,clock
from cascade_data import ORDERS,INPUT,BATCH

CASES = dict(S=(1,3,False),P=(2,2,False),R=(2,2,True),T=(2,3,False),U=(2,3,True),
             D=(3,2,False),E=(3,2,True))
N = 384
TIMES = (0,1,2,3,5,8,12)
SWITCH = dict(alias=4,colour=2)


def panel(seed,k,salt=245307):
    rng = np.random.default_rng([salt,seed,ord(k)])
    depth,ways,rev = CASES[k]
    nodes = keys(rng,N,depth,ways,True)
    order = rng.random((N,depth,ways)).argsort(-1)
    colour = ORDERS[rng.permutation(np.arange(N)%6),:ways].copy()
    count = 4 if k=="S" else 8
    rows = np.repeat(np.arange(N),count)
    bits = np.arange(len(rows))%count
    given = colour[rows]
    reverse = (bits&2)>0
    given[reverse,:2] = given[reverse,1::-1]
    t = story(nodes[rows],given,order[rows],rev,bits%2,(bits&4)>0)
    target = colour[rows,(bits^(bits>>1)^(bits>>2))&1]
    assert np.array_equal(t.y,target)
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    return t,dict(inputs=h.hexdigest(),gold=symbols(t.y))


def walk(net,p,state,e,steps,freeze=False):
    out = {}
    for i in range(steps+1):
        v,m = net.step(state,e if i==0 else torch.zeros_like(e),p)
        state = v,(state[1] if freeze else m)
        if i in TIMES:
            score = net.read(state,p)
            assert torch.isfinite(score).all()
            out[i] = score
    return out


def exchange(state,mask,idx):
    a,b = state
    return (a[idx] if mask in ("nodes","all") else a,
            b[idx] if b is not None and mask in ("links","all") else b)


@torch.inference_mode()
def observe(net,seed,k,device,salt=245307,small=False):
    t,report = panel(seed,k,salt)
    p = net.physical()
    out = defaultdict(list)
    size = 192
    row = torch.arange(size,device=device)
    for start in range(0,size if small else len(t.y),size):
        x = torch.from_numpy(t.x[:,start:start+size]).to(device)
        s = net.zero(x[0])
        e = net.drive(x)
        for v in e[:t.start]:
            s = net.step(s,v,p)
        cue = e[t.start]
        normal = walk(net,p,s,cue,max(TIMES))
        expected = normal[WAIT]
        torch.testing.assert_close(expected,net(x),atol=.00015,rtol=.0004)
        for tick,v in normal.items():
            out[str(tick)].append(v.argmax(1))
        if k in "PR":
            live = s[1] is not None
            for target,m in SWITCH.items():
                idx = row^m
                assert torch.equal(cue,cue[idx])
                for what in (("nodes","links","all") if live else ("nodes","all")):
                    q = walk(net,p,exchange(s,what,idx),cue,WAIT)[WAIT]
                    if what=="all" or not live:
                        torch.testing.assert_close(q,expected[idx],atol=.00005,rtol=.0003)
                        assert torch.equal(q.argmax(1),expected[idx].argmax(1))
                    out[target+"_"+what].append(q.argmax(1))
            if live:
                out["freeze"].append(walk(net,p,s,cue,WAIT,True)[WAIT].argmax(1))
    return dict(**report,answer={j:symbols(torch.cat(v).cpu()) for j,v in out.items()})


def verify_trial(trial,held,depth,ways):
    seq,y = trial.x,trial.y
    assert seq.dtype==np.float32 and y.dtype==np.int64
    assert trial.start==trial.end==depth*ways*2 and not seq[trial.end+1:].any()
    x = seq[:trial.start+1:2]
    assert not seq[1:trial.start:2].any()
    np.testing.assert_allclose((x*x).sum(-1),1.,atol=.000001)
    assert not x[-1,:,HALF:].any()
    for events,want in zip(x.transpose(1,0,2),y,strict=True):
        edges = {}
        for v in events[:-1]:
            a = tuple((v[:HALF]>0).tolist())
            assert a not in edges and sum(a)%2==held
            if v[HALF:2*HALF].any():
                b = tuple((v[HALF:2*HALF]>0).tolist())
                assert sum(b)%2==held and not v[2*HALF:].any()
                edges[a] = b
            else:
                assert (v[2*HALF:]>0).sum()==1
                edges[a] = int(v[2*HALF:].argmax())
        # Decode the world directly from the emitted numbers, independent of the generator.
        assert len(edges)==ways*depth
        assert set(v for v in edges.values() if isinstance(v,tuple))<=set(edges)
        code = tuple((events[-1,:HALF]>0).tolist())
        for _ in range(depth):
            code = edges[code]
        assert code==want


def check(device):
    for seed in (1,2,3):
        for j in (0,1,1800,1801,4500,4501,4505,4508,4511):
            t = practice(seed,j)
            verify_trial(t,False,*setting(j)[:2])
        for k,(depth,ways,_) in CASES.items():
            t,d = panel(seed,k)
            verify_trial(t,True,depth,ways)
            n = len(t.y)
            assert (np.bincount(t.y)==n//3).all()
            for switch in (1,2) if k=="S" else (1,2,4):
                donor = np.arange(n)^switch
                assert (t.y!=t.y[donor]).all()
                if switch==1:
                    assert np.array_equal(t.x[:t.start],t.x[:t.start,donor])
                else:
                    assert np.array_equal(t.x[t.start:],t.x[t.start:,donor])
                changed = (t.x!=t.x[:,donor]).any(-1).sum(0)
                assert (changed==(1 if switch==1 else 2)).all()
    for a in "CFGP":
        m = make(a,1).eval().to(device)
        for k in CASES:
            r = observe(m,1,k,device,small=True)
            assert all(len(v)==192 for v in r["answer"].values())
    print("Panels, responses, held keys, independent reconstruction, single-bit changes and full swaps checked")


def run(n,device,tag=TAG,steps=STEPS,factory=make,salt=245307):
    net,m = endpoint(n,device,tag,factory,steps)
    panels = {k:observe(net,int(n[1]),k,device,salt) for k in CASES}
    save_json(WORK/f"{tag}_{n}_result.json",dict(meta=m,panels=panels))
    print(clock(),tag,n,"recorded",flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names",nargs="+",choices=("check",*NAMES))
    a.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    opt = a.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if opt.names==["check"]:
        check(opt.device)
    else:
        for n in opt.names:
            run(n,opt.device)
