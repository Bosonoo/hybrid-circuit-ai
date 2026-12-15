"""CPX. Exchange the evolving memory between two counterfactual worlds."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_time_test import data,metadata,initial,make,reconstruct,TAG,STEPS,NAMES,WORK
from cascade_test import endpoint,save_json,symbols,clock
from chain_pulse_test import exchange

SALT = 381239
BANK = [(d,o) for d in (2,3) for o in ("f","r")]


def panel(seed,d,o):
    return data(seed,"A",d,o,salt=SALT)["A"+str(d)+o]


def tick(net,state,sensor,p,clamp):
    v,m = net.step(state,sensor,p)
    return v,state[1] if clamp else m


def finish(net,p,state,e,u,clamp):
    for signal in e[u:]:
        state = tick(net,state,signal,p,clamp)
    return net.read(state,p)


def swap_bank(net,p,state,tail,u,bit,row,clamp,live):
    mate = row^(1<<bit)
    assert torch.equal(tail,tail[:,mate])
    # Exactly one selected state exchange. The other worlds only
    # provide the hypothetical state at time u, never later events.
    return {part:finish(net,p,exchange(state,part,mate),tail,u,clamp)
            for part in (("links","nodes","all") if live else ("all",))}


def evaluate(net,p,hist,tail,depth,clamp,device):
    live = hist[1] is not None
    size = len(hist[0])
    row = torch.arange(size,device=device)
    expected = finish(net,p,hist,tail,0,clamp)
    out = {"usual":expected.argmax(1)}
    state = hist
    for u,event in enumerate(tail):
        for j in range(1,depth+1):
            mate = row^(1<<j)
            z = swap_bank(net,p,state,tail,u,j,row,clamp,live)
            torch.testing.assert_close(z["all"],expected[mate],atol=.00005,rtol=.0003)
            assert torch.equal(z["all"].argmax(1),out["usual"][mate])
            if live:
                torch.testing.assert_close(z["links"][mate],z["nodes"],atol=.00005,rtol=.0003)
                assert torch.equal(z["nodes"].argmax(1),z["links"][mate].argmax(1))
            for mode,score in z.items():
                assert torch.isfinite(score).all()
                out[f"{u}-{j}-{mode}"] = score.argmax(1)
        state = tick(net,state,event,p,clamp)
    assert torch.equal(net.read(state,p).argmax(1),out["usual"])
    return out


@torch.inference_mode()
def observe(net,t,d,device,test=False):
    p = net.physical()
    end = t.start+3*d
    size = 16 if test else 384
    cases = defaultdict(list)
    for j in range(0,size if test else len(t.y),size):
        x = torch.from_numpy(t.x[:end,j:j+size]).to(device)
        e = net.drive(x)
        state = net.zero(x[0])
        for s in e[:t.start]:
            state = net.step(state,s,p)
        tail = e[t.start:]
        ref = net(x)
        expected = finish(net,p,state,tail,0,False)
        torch.testing.assert_close(ref,expected,atol=.00015,rtol=.0005)
        assert torch.equal(ref.argmax(1),expected.argmax(1))
        for name in (("live","clamp") if state[1] is not None else ("live",)):
            found = evaluate(net,p,state,tail,d,name=="clamp",device)
            for k,result in found.items():
                cases[name+"-"+k].append(result)
    return dict(**metadata(t),answers={k:symbols(torch.cat(r).cpu()) for k,r in cases.items()})


def check(device):
    for d,o in BANK:
        for seed in (1,2,3):
            t = panel(seed,d,o)
            reconstruct(t,d,d)
            assert metadata(t)["inputs"]!=metadata(data(seed,"A",d,o)["A"+str(d)+o])["inputs"]
            for bit in range(1,d+1):
                g = t.y.reshape(-1,2**(d+1))
                assert (g!=g[:,np.arange(g.shape[1])^(1<<bit)]).all()
    for a in "CFGP":
        net = initial(a,1).eval().to(device)
        for d,o in BANK:
            row = observe(net,panel(1,d,o),d,device,True)
            assert all(len(q)==16 for q in row["answers"].values())
        print(a,"all swaps and paths verified",device,flush=True)


def run(name,device):
    net,m = endpoint(name,device,TAG,make,STEPS)
    out = {str(d)+o:observe(net,panel(int(name[1]),d,o),d,device) for d,o in BANK}
    save_json(WORK/f"CPX_{name}_result.json",dict(meta=m,panels=out),compact=True)
    print(clock(),"CPX",name,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=("check",*NAMES))
    ap.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    opt = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if opt.names==["check"]:
        check(opt.device)
    else:
        for n in opt.names:
            run(n,opt.device)
