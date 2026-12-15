"""CAH. Separate self feedback from connections between different nodes."""
from pathlib import Path
import sys
import argparse
import torch
from torch.nn import functional as F
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import challenge,DECODE
from cascade_model import Control,make
from cascade_fit import STEPS, ORDER, clock,feedhash
from cascade_test import endpoint, symbols, change, tail
from pulse_pair import cases
from lessons import WORK,save_json

PANELS = ("S","L","0","1")
CUTS = ("self","loud","uniform")


def remove(paths,mode):
    n = paths.shape[-1]
    if not mode:
        return 0.
    if mode=="self":
        return paths.diagonal(dim1=1,dim2=2)
    assert mode in ("loud","uniform")
    magnitudes = paths.abs() if mode=="loud" else torch.rand_like(paths)
    magnitudes.diagonal(dim1=1,dim2=2).fill_(-1.)
    k = magnitudes.argmax(-1,keepdim=True)
    return paths.gather(2,k).squeeze(-1)


def advance(net,state,e,p,mode,withdraw=remove):
    v,m = state
    if isinstance(net,Control):
        g = net.rnn
        i,j,k = F.linear(e,g.weight_ih_l0,g.bias_ih_l0).chunk(3,1)
        a,b,c = F.linear(v,g.weight_hh_l0,g.bias_hh_l0).chunk(3,1)
        rr = (i+a).sigmoid()
        keep = (j+b).sigmoid()
        paths = rr[:,:,None]*g.weight_hh_l0.chunk(3,0)[2]*v[:,None,:]
        out = keep*v+(1.-keep)*(k+rr*c-withdraw(paths,mode)).tanh()
        return (out,None),paths
    keep,gain,div,fixed,variable = p
    sent = (gain*v).tanh()
    coeff = fixed if m is None else fixed+variable*m
    paths = coeff * sent[:,None,:]
    signal = (sent @ fixed.T if m is None else
              torch.bmm(coeff,sent[:,:,None]).squeeze(-1))
    target = e*div+signal-withdraw(paths,mode)
    nxt = keep*v+(1.-keep)*target
    if m is not None:
        u = (4.*(target-v)).tanh()
        event = .42*u.unsqueeze(2)*u.unsqueeze(1)
        m = .995*(1.-event.abs())*m+event
    return (nxt,m),paths


def stats(paths):
    # Accumulate sufficient statistics. Select the strongest tenth per
    # receiver as in CA1. Count globally strong terms separately.
    n = paths.shape[-1]
    b = len(paths)
    k = round(.10*n)
    mag = paths.abs()
    ids = mag.topk(k,dim=2).indices
    self_top = (ids==torch.arange(n,device=paths.device)[None,:,None]).sum()
    across = mag.flatten(1).topk(32,dim=1).indices
    global_self = (across%(n+1)==0).sum()
    diag = mag.diagonal(dim1=1,dim2=2)
    return torch.stack((self_top.double(),global_self.double(),diag.double().sum(),mag.double().sum(),
                        paths.new_tensor(b*n*k,dtype=torch.float64), paths.new_tensor(32*b,dtype=torch.float64)))


def exchange(s,mode):
    v,m = s
    if mode=="whole":
        return change(s,"swap_node")[0],None if m is None else change(s,"swap_link")[1]
    if mode in ("nodes","links"):
        return change(s,"swap_"+mode[:-1])
    other = change(s,"swap_link")[1]
    mask = torch.eye(v.shape[1],dtype=torch.bool,device=v.device)[None]
    if mode=="between":
        return v,torch.where(mask,m,other)
    assert mode=="diagonal"
    return v,torch.where(mask,other,m)


@torch.no_grad()
def observe(net,trial,seed,panel,device,advance_fn=advance):
    torch.manual_seed(805570 + seed*16 + PANELS.index(panel))
    p = net.physical()
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,trial)
    predictions = {}
    rec = []
    for i in range(0,len(trial.y),96):
        x = torch.from_numpy(trial.x[:trial.end+1+DECODE,i:i+96]).to(device)
        u = net.drive(x)
        s = net.zero(x[0])
        def save(k,y):
            predictions.setdefault(k,[]).append(y.argmax(1))
        for j,e in enumerate(u[:trial.end]):
            s = net.step(s,e,p)
        if panel=="S":
            assert trial.start==trial.end
            modes = ["nodes","whole"]
            if s[1] is not None:
                modes += ["links","diagonal","between"]
            for k in modes:
                save(k,tail(net,p,exchange(s,k),u[trial.end:]))
        rows = []
        for cut in (None,)+CUTS:
            states = s
            for e in u[trial.end:]:
                nxt,paths = advance_fn(net,states,e,p,cut)
                if cut is None:
                    ref = net.step(states,e,p)
                    for a,b in zip(nxt,ref,strict=True):
                        if a is not None:
                            torch.testing.assert_close(a,b,atol=2.e-6,rtol=1.e-5)
                    nxt = ref
                    rows.append(stats(paths))
                states = nxt
            save(cut or "full",net.read(states,p))
        rec.append(torch.stack(rows))
    sums = torch.stack(rec).sum(0).cpu().tolist()
    return dict(inputs=h.hexdigest(),gold=symbols(trial.y),terms=sums,
                answer={k:symbols(torch.cat(v).cpu()) for k,v in predictions.items()})


def measure(name,device,tag="CA1",factory=make,steps=STEPS,get=challenge,triples=cases,fn=advance):
    net,meta = endpoint(name,device,tag,factory,steps)
    seed = int(name[1])
    out = {}
    print(clock(),tag,name,"begin")
    for k in PANELS:
        trial = (get if k in ("S","L") else triples)(seed,k)
        out[k] = observe(net,trial,seed,k,device,fn)
    save_json(WORK/f"CAH_{tag}_{name}_result.json",dict(meta=meta,panels=out))
    print(clock(),tag,name,"recorded")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=ORDER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        measure(name,"cpu")
