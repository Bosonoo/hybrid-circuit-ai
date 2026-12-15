"""CPT. Test an advance time prediction against every assignment of the links."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_pulse_fit import keys,make,initial,NAMES,STEPS,TAG,WAIT,HALF
from cascade_test import endpoint,save_json,feedhash,symbols,WORK,clock
from cascade_data import ORDERS,INPUT,Trial,RGB,LEVEL

N,STEPS_AFTER = 96,20
DIRECTIONS = ("f","r")
BANKS = [("A",d,o) for d in range(1,7) for o in DIRECTIONS]+[("B",4,o) for o in DIRECTIONS]


def data(seed,kind,depth,direction,salt=None):
    # Index low bit = question choice. Then one switch per layer
    # from the outermost to innermost, ending with the colour.
    if salt is None:
        salt = 381217 if kind=="A" else 381218
    rng = np.random.default_rng([salt,seed,depth])
    nodes = keys(rng,N,depth,2,True)
    order = rng.random((N,depth,2)).argsort(-1)
    colours = ORDERS[rng.permutation(np.arange(N)%6),:2].copy()
    count = 2**(depth+1)
    index = np.repeat(np.arange(N),count)
    n = len(index)
    bits = np.arange(n)%count
    branch = bits%2
    swap = ((bits[:,None]>>np.arange(1,depth+1))&1).astype(bool)
    raw = np.zeros((n,depth,2,INPUT),dtype=np.float32)
    raw[:,:,:,:HALF] = nodes[index]*LEVEL
    raw[:,:-1,:,HALF:2*HALF] = nodes[index,1:]*LEVEL
    raw[:,-1,:,2*HALF:] = RGB[colours[index]]*LEVEL
    raw[swap,:,HALF:] = raw[swap,::-1,HALF:]
    facts = raw[np.arange(n)[:,None,None],np.arange(depth)[None,:,None],order[index]]
    if direction=="r":
        facts = facts[:,::-1]
    start = depth*4
    common = facts.reshape(n,depth*2,INPUT).transpose(1,0,2)
    bank = {}
    for remaining in ([depth] if kind=="A" else range(1,depth+1)):
        first = depth-remaining
        x = np.zeros((start+1+STEPS_AFTER,n,INPUT),dtype=np.float32)
        x[:start:2] = common
        x[start,:,:HALF] = nodes[index,first,branch]
        dest = (branch+swap[:,first:].sum(1))%2
        y = colours[index,dest]
        bank[kind+str(remaining)+direction] = Trial(x,y,start,start)
    return bank


def metadata(t):
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    return dict(inputs=h.hexdigest(),gold=symbols(t.y))


def codes(x):
    signs = x>0
    assert np.all((signs.sum(-1)%2)==1)
    return signs.astype(np.int32) @ (1<<np.arange(HALF,dtype=np.int32))


def reconstruct(t,depth,remaining):
    # Decode the supplied event vectors. Follow their addresses,
    # including reversals and changes to interior associations.
    x,n = t.x,len(t.y)
    assert n==N*2**(depth+1) and t.start==t.end==depth*4
    assert not x[1:t.start:2].any() and not x[t.end+1:].any()
    np.testing.assert_allclose((x[:t.end+1:2]**2).sum(-1),1.,atol=.000001)
    assert not x[t.start,:,HALF:].any()
    events = x[:t.start:2].transpose(1,0,2)
    source = codes(events[:,:,:HALF])
    assert (np.diff(np.sort(source,axis=1))>0).all()
    key = codes(x[t.start,:,:HALF])
    for j in range(remaining):
        mask = source==key[:,None]
        assert (mask.sum(1)==1).all()
        edge = events[np.arange(n),mask.argmax(1)]
        if j<remaining-1:
            assert not edge[:,2*HALF:].any()
            key = codes(edge[:,HALF:2*HALF])
        else:
            assert not edge[:,HALF:2*HALF].any()
            assert (edge[:,2*HALF:]>0).sum()==n
            assert np.array_equal(edge[:,2*HALF:].argmax(1),t.y)
    assert (np.bincount(t.y)==n//3).all()
    for i in range(depth+1):
        mate = np.arange(n)^(1<<i)
        assert (t.y!=t.y[mate]).all() if i==0 or i>depth-remaining else (t.y==t.y[mate]).all()
        diff = (x[:t.start+1:2]!=x[:t.start+1:2,mate]).any(-1)
        assert (diff[-1]==(i==0)).all() and (diff[:-1].sum(0)==(0 if i==0 else 2)).all()


@torch.inference_mode()
def observe(net,bank,device,small=False):
    p = net.physical()
    first = next(iter(bank.values()))
    start = first.start
    assert all(np.array_equal(t.x[:start],first.x[:start]) for t in bank.values())
    out = defaultdict(list)
    size = 384
    for j in range(0,size if small else len(first.y),size):
        ix = slice(j,j+size)
        xs = torch.from_numpy(first.x[:start,ix]).to(device)
        memory = net.zero(xs[0])
        for e in net.drive(xs):
            memory = net.step(memory,e,p)
        before = tuple(x.clone() for x in memory if x is not None)
        for key,t in bank.items():
            state = memory
            tail = torch.from_numpy(t.x[start:,ix]).to(device)
            outputs = []
            for step,e in enumerate(net.drive(tail)):
                state = net.step(state,e,p)
                ans = net.read(state,p)
                if step==WAIT and j==0:
                    ref = net(torch.cat([xs,tail[:WAIT+1]]))
                    torch.testing.assert_close(ans,ref,atol=.00015,rtol=.0004)
                outputs.append(ans)
            v = torch.stack(outputs)
            assert torch.isfinite(v).all()
            out[key].append(v.argmax(-1))
            assert all(torch.equal(b,memory[i]) for i,b in enumerate(before))
    return {key:dict(**metadata(bank[key]),answers=[symbols(row) for row in torch.cat(lst,1).cpu()])
            for key,lst in out.items()}


def check(device):
    for seed in (1,2,3):
        for kind,depth,direction in BANKS:
            group = data(seed,kind,depth,direction)
            for k,t in group.items():
                reconstruct(t,depth,int(k[1]))
                if direction=="f":
                    n = len(t.y)
                    prior = data(seed,kind,depth,"r")[k[:-1]+"r"]
                    assert np.array_equal(t.y,prior.y)
                    assert np.array_equal(t.x[t.start:],prior.x[t.start:])
                    original = t.x[:t.start:2].reshape(depth,2,n,INPUT)
                    rev = prior.x[:t.start:2].reshape(depth,2,n,INPUT)
                    assert np.array_equal(original,rev[::-1])
    for a in "CFGP":
        net = initial(a,1).eval().to(device)
        for kind,d,order in (("A",6,"f"),("B",4,"r")):
            result = observe(net,data(1,kind,d,order),device,True)
            for q in result.values():
                assert len(q["answers"])==21 and {len(z) for z in q["answers"]}=={384}
    print("Every path, swap, common input, reverse order and stepping check passed",device)


def run(n,device):
    net,m = endpoint(n,device,TAG,make,STEPS)
    panels = {}
    for config in BANKS:
        panels.update(observe(net,data(int(n[1]),*config),device))
    assert len(panels)==20
    save_json(WORK/f"CPT_{n}_result.json",dict(meta=m,panels=panels),compact=True)
    print(clock(),"CPT",n,"recorded",flush=True)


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
