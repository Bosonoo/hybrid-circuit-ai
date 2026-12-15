"""DW1R. Keep the first direction available, with the same output population."""
from pathlib import Path
import argparse
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_fit import (setup,WORK,NAMES,digest,Codec,Pool,UPDATES,fit,validate,clock)
from world_circuit import Mixed,make as previous
from lessons import load_json

STEPS = UPDATES
TAG = "DW1R"
ROOTS = WORK/"DW1_untrained.pt"


def wire(raw,condition=""):
    """Transport the later four logits in the first pulse's frame.

    Code order is 2,4,6,8. Cyclic order is 6,8,4,2. Reorder explicitly
    so the four fixed wires are visible. There is no language input here.
    """
    assert condition in ("","rotate","uniform")
    down,left,right,up = raw[...,8:12].unbind(-1)
    u = torch.stack((right,up,left,down),-1)
    first,offset = u[...,:1,:],u[...,1:,:]
    if condition=="rotate":
        first = first.roll(1,-1)
    key = first if condition!="uniform" else torch.zeros_like(first)
    weight = key.log_softmax(-1).unsqueeze(-1)
    legs = torch.stack([offset.roll(d,-1) for d in range(4)],-2)
    signal = torch.logsumexp(legs+weight,dim=-2)
    a,b,c,d = torch.cat((first,signal),-2).unbind(-1)
    movement = torch.stack((d,c,a,b),-1)
    return torch.cat((raw[...,:8],movement,raw[...,12:]),-1)


class Relative(Mixed):
    condition = ""

    def reply(self,drive,p=None):
        return wire(super().reply(drive,p),self.condition)


def make(n):
    return Relative(n[0],int(n[1]))


def roots():
    # Never export trained parameters. Only the initial tensors are reused.
    result = {}
    for n in NAMES:
        item = torch.load(WORK/f"DW1_{n}.pt",map_location="cpu",weights_only=True)
        m = load_json(WORK/f"DW1_{n}_train.json")
        assert m==item["meta"] and m["name"]==n
        assert m["model_parent"]==digest(item["initial"])!=m["model_hash"]
        result[n] = item["initial"]
    if ROOTS.exists():
        old = torch.load(ROOTS,map_location="cpu",weights_only=True)
        assert set(old)==set(result) and all(digest(old[n])==digest(v) for n,v in result.items())
    else:
        torch.save(result,ROOTS)
    print("Six initial parameter sets saved and checked")


def start(n):
    f = os.environ.get("CIRCUIT_INITIAL",ROOTS)
    initial = torch.load(f,map_location="cpu",weights_only=True)[n]
    net = make(n)
    net.load_state_dict(initial,strict=True)
    assert digest(net.state_dict())==digest(initial)
    return net


def check(device,graph):
    c = Codec()
    assert tuple(c.ids[s] for s in "2468")==tuple(range(8,12))
    for n in NAMES:
        assert digest(previous(n).state_dict())==digest(make(n).state_dict())
        start(n)
    t = torch.randn(4,3,25,227,device=device,dtype=torch.float64)
    out = wire(t)
    ids = [c.ids[s] for s in "6842"]
    assert torch.equal(t[...,:1,:],out[...,:1,:])
    assert torch.equal(t[...,:8],out[...,:8]) and torch.equal(t[...,12:],out[...,12:])
    q = t[...,ids].exp()
    ref = out[...,ids].exp()
    torch.testing.assert_close(q.sum(-1),ref.sum(-1))
    for d in range(4):
        y = sum(q[...,:1,i]*q[...,1:,(d-i)%4] for i in range(4))/q[...,:1,:].sum(-1)
        torch.testing.assert_close(y,ref[...,1:,d])
    torch.testing.assert_close(wire(t,"rotate")[...,ids].exp(),ref.roll(1,-1))
    flat = wire(t,"uniform")[...,1:,ids].exp()
    torch.testing.assert_close(flat,q[...,1:,:].mean(-1,keepdim=True).expand_as(flat))
    validate(device,graph,make)
    print("Rotation, total pen mass, untrained states and comparison checked")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=["check","roots"]+list(NAMES))
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    opts = parser.parse_args()
    setup()
    graph = opts.device=="cuda"
    if opts.names==["roots"]:
        roots()
    elif opts.names==["check"]:
        check(opts.device,graph)
    else:
        c = Codec()
        assert tuple(c.ids[s] for s in "2468")==tuple(range(8,12))
        for n in opts.names:
            print(clock(),TAG,n,"preparing examples",flush=True)
            fit(n,c,Pool(c,int(n[1])),opts.device,graph,TAG,STEPS,start)
