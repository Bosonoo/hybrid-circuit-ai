"""CP1. A single question that may need two associations. No reserved stories used here."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_model import make as original
from cascade_data import INPUT,BATCH,Trial,RGB,LEVEL,HALF
from word_voltage import ARMS,NAMES,PlasticControl
from cascade_fit import WORK,fit,digest

TAG,STEPS,WAIT = "CP1",18000,5
INIT = WORK/"CP1_untrained.pt"


def initial(arm,seed):
    if arm!="P":
        return original(arm,seed)
    torch.manual_seed(530285+seed)
    net = PlasticControl()
    net.answer = nn.Linear(net.width,3)
    return net


def save_start():
    obj = {n:initial(n[0],int(n[1])).state_dict() for n in NAMES}
    if INIT.exists():
        prior = torch.load(INIT,weights_only=True,map_location="cpu")
        assert set(prior)==set(obj) and all(digest(prior[n])==digest(obj[n]) for n in obj)
    else:
        torch.save(obj,INIT)
    print("Fixed twelve untrained starts checked")


def make(arm,seed):
    net = initial(arm,seed)
    starts = torch.load(INIT,map_location="cpu",weights_only=True)
    net.load_state_dict(starts[arm+str(seed)],strict=True)
    return net


def keys(rng,n,layers,ways,held=False):
    # Draw 11 bits independently, then a parity bit. No repeated identifiers.
    a = rng.integers(0,1<<(HALF-1),size=(n,layers*ways),dtype=np.int32)
    while True:
        bad = (np.diff(np.sort(a,axis=1),axis=1)==0).any(1)
        if not bad.any():
            break
        a[bad] = rng.integers(0,1<<(HALF-1),size=(bad.sum(),a.shape[1]),dtype=np.int32)
    pat = (a[:,:,None]>>np.arange(HALF-1))&1
    parity = (pat.sum(-1,keepdims=True)+int(held))%2
    signs = 2*np.concatenate([pat,parity],axis=-1)-1
    return (signs.astype(np.float32)/np.float32(np.sqrt(HALF))).reshape(n,layers,ways,HALF)


def story(nodes,colour,order,reverse,question,exchange,wait=WAIT):
    n,depth,ways,_ = nodes.shape
    raw = np.zeros((n,depth,ways,INPUT),dtype=np.float32)
    raw[:,:,:,:HALF] = nodes*LEVEL
    if depth>1:
        raw[:,:-1,:,HALF:2*HALF] = nodes[:,1:]*LEVEL
        # Only ever exchange the first pair in the first definitions.
        pair = raw[exchange,0,:2,HALF:2*HALF]
        raw[exchange,0,:2,HALF:2*HALF] = pair[:,::-1]
    raw[:,-1,:,2*HALF:] = RGB[colour]*LEVEL
    events = raw[np.arange(n)[:,None,None],np.arange(depth)[None,:,None],order]
    if reverse:
        events = events[:,::-1]
    last = 2*depth*ways
    seq = np.zeros((last+1+wait,n,INPUT),dtype=np.float32)
    seq[:last:2] = events.reshape(n,depth*ways,INPUT).transpose(1,0,2)
    seq[last,:,:HALF] = nodes[np.arange(n),0,question]
    goal = question.copy()
    goal[exchange] ^= 1
    return Trial(seq,colour[np.arange(n),goal].astype(np.int64),last,last)


def setting(step):
    # A layer with a colour is a single link. No harder stories in practice.
    if step<1800:
        return 1,2+step%2,False
    if step<4500:
        return 2,2,bool(step%2)
    i = step%12
    if i<2:
        return 1,2+i,False
    return 2,(2 if i<8 else 3),bool(i%2)


def practice(seed,step,plan=setting):
    rng = np.random.default_rng([191124,seed,step])
    depth,ways,rev = plan(step)
    nodes = keys(rng,BATCH,depth,ways)
    order = rng.random((BATCH,depth,ways)).argsort(-1)
    colour = rng.integers(3,size=(BATCH,ways))
    q = rng.integers(ways,size=BATCH)
    return story(nodes,colour,order,rev,q,np.zeros(BATCH,dtype=bool))


def check(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for s in (1,2,3):
        arms = [make(a,s) for a in ARMS]
        sizes = [sum(v.numel() for v in m.parameters()) for m in arms]
        assert max(sizes)/min(sizes)<1.02
        assert digest(arms[0].state_dict())==digest(arms[1].state_dict())
        for net in arms:
            net.to(device)
            for i in (0,1,1800,1801,4508,4509):
                sample = practice(s,i)
                x = torch.from_numpy(sample.x).to(device)
                t = torch.from_numpy(sample.y).to(device)
                v = net(x)
                assert v.shape==(BATCH,3)
                net.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(v,t).backward()
                assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
                with torch.inference_mode():
                    p = net.physical()
                    state = net.zero(x[0])
                    for e in net.drive(x):
                        state = net.step(state,e,p)
                    torch.testing.assert_close(net.read(state,p),v,atol=.0001,rtol=.0001)
    print("Twelve starts, steps, all practice conditions and gradients checked",sizes)


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("names",nargs="+",choices=(*NAMES,"roots","check"))
    args.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    opt = args.parse_args()
    if opt.names==["roots"]:
        save_start()
    elif opt.names==["check"]:
        check(opt.device)
    else:
        for n in opt.names:
            fit(n,opt.device,make,TAG,STEPS,practice,NAMES)
