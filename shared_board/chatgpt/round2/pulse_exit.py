"""CAV. The same last clue, briefly or sustained. Limit either end of a link."""
from pathlib import Path
import sys
import argparse
import torch
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_time import ORDER,PANELS,build,clock,save_json,symbols,endpoint,WORK,DECODE
from cascade_paths import advance

DRIVE = dict(hit=(1.,0.,0.,0.),hold=(1.,)*4,half=(.5,)*4,low=(.25,)*4)
ROUTES = ("all","in","out","random","one")


def external(x):
    a = x.clone()
    a.diagonal(dim1=1,dim2=2).zero_()
    return a


def choice(x,mode,group=1,rng=None):
    b,n,_ = x.shape
    assert n>10 and b%group==0
    k = 1 if mode=="one" else round((n-1)*.1)
    dim = 2 if mode=="in" else 1
    score = torch.rand((b//group,n,n),generator=rng) if mode=="random" else x.abs()
    score.diagonal(dim1=1,dim2=2).fill_(-1.)
    idx = score.topk(k,dim=dim).indices
    if mode=="random":
        idx = idx.repeat_interleave(group,dim=0)
    return idx,dim


def selected(x,mode,group=1,rng=None):
    idx,dim = choice(x,mode,group,rng)
    return torch.zeros_like(x).scatter_(dim,idx,x.gather(dim,idx))


def describe(x):
    a = external(x)
    large = a.gather(2,a.abs().argmax(-1,keepdim=True)).squeeze(-1)
    total = a.sum(2)
    reversed_sign = ((large*total)<0).sum()
    intact = a.abs().double().sum()
    return torch.stack((reversed_sign,torch.tensor(large.numel()),intact,
                        total.abs().double().sum(),selected(a,"in").abs().double().sum(),
                        selected(a,"out").abs().double().sum())).double()


@torch.inference_mode()
def read(net,seed,p,short=False):
    t,data = build(seed,p)
    group = 2 if p=="S" else 3
    par = net.physical()
    out,stats = defaultdict(list),[]
    assert DECODE==3
    for i in range(0,96 if short else len(t.y),96):
        x = torch.from_numpy(t.x[:,i:i+96])
        state = net.zero(x[0])
        for e in net.drive(x)[:t.end]:
            state = net.step(state,e,par)
        for d,schedule in DRIVE.items():
            seq = torch.tensor(schedule)[:,None,None]*x[t.end]
            signals = net.drive(seq)
            for route in ROUTES:
                st = state
                g = torch.Generator().manual_seed(379051+seed*17000+PANELS.index(p)*4000+i)
                def withdraw(a,label):
                    if label=="all":
                        return a.new_zeros(a.shape[:2])
                    return (external(a)-selected(a,label,group,g)).sum(-1)
                for e in signals:
                    if route=="all":
                        if d=="hit":
                            trial,a = advance(net,st,e,par,route,withdraw=withdraw)
                            stats.append(describe(a))
                        st = net.step(st,e,par)
                        if d=="hit" and i==0:
                            torch.testing.assert_close(st[0],trial[0],atol=.00005,rtol=.0005)
                    else:
                        st,_ = advance(net,st,e,par,route,withdraw=withdraw)
                z = net.read(st,par)
                assert torch.isfinite(z).all()
                if i==0 and route=="all":
                    ref = net(torch.cat((x[:t.end],seq)))
                    torch.testing.assert_close(z,ref,atol=.0004,rtol=.0004)
                out[d+"_"+route].append(z.argmax(-1))
    data["answer"] = {k:symbols(torch.cat(v)) for k,v in out.items()}
    data["totals"] = torch.stack(stats).sum(0).tolist()
    return data


def inspect(n,tag):
    net,m = endpoint(n,"cpu",tag)
    data = {p:read(net,int(n[1]),p) for p in PANELS}
    save_json(WORK/f"CAV_{tag}_{n}_result.json",dict(meta=m,panels=data))
    print(clock(),tag,n,"sustained inputs recorded",flush=True)


def check():
    from cascade_model import make
    gen = torch.Generator().manual_seed(990191)
    x = torch.randn((9,80,80),generator=gen)
    assert sum(v*v for v in DRIVE["half"])==sum(DRIVE["hit"])==sum(DRIVE["low"])
    for r in ROUTES[1:]:
        m = selected(x,r,3,gen)
        assert not m.diagonal(dim1=1,dim2=2).any()
        assert (m.ne(0).sum(2 if r=="in" else 1)==(1 if r=="one" else 8)).all()
        if r=="random":
            assert torch.equal(m[::3].ne(0),m[1::3].ne(0))
        else:
            axis = 2 if r=="in" else 1
            assert ((external(x)-m).abs().amax(axis)<=m.abs().masked_fill(m==0,torch.inf).amin(axis)).all()
    for n in ("C1","F1","G1"):
        net = make(n[0],1)
        for p in PANELS:
            v = read(net,1,p,True)
            assert len(v["answer"])==20
            assert v["totals"][1]==96*4*(58 if n=="G1" else 80)
    print("Passed current, mask, equality and four-step checks on untrained networks.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER+["check"])
    p.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    a = p.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        if n=="check":
            check()
        else:
            inspect(n,a.source)
