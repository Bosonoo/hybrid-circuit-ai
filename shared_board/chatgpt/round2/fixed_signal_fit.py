"""FP1. A pending answer and a constant answer request. No held data here."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import INPUT,BATCH,BITS,Trial
from linger_data import sample
from word_voltage import make as initial,ARMS,NAMES
from cascade_fit import WORK,fit,digest

TAG,STEPS,WAIT = "FP1",12000,3
INIT = WORK/"FP1_untrained.pt"
TRIGGER = np.zeros(INPUT,dtype=np.float32)
TRIGGER[BITS:] = np.float32(-1./np.sqrt(3))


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


def issue(t,delay,go):
    at = t.end+1+delay
    x = np.zeros((at+1+WAIT,len(t.y),INPUT),dtype=np.float32)
    x[:t.end+1] = t.x[:t.end+1]
    x[at,go] = TRIGGER
    return Trial(x,np.where(go,t.y,3),at,at)


def practice(seed,step):
    rng = np.random.default_rng([706513,seed,step])
    delay = int(rng.integers(3 if step<2400 else 9))
    go = rng.permutation(BATCH)<3*BATCH//4
    return issue(sample(seed,step,"CA1R"),delay,go)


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
            for i in (0,1,2398,2399,2400,2401,11998,11999):
                sample = practice(s,i)
                x = torch.from_numpy(sample.x).to(device)
                t = torch.from_numpy(sample.y).to(device)
                v = net(x)
                assert v.shape==(BATCH,4)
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
