"""CAR. Keep only one or a tenth of inputs on each step of the reply."""
import argparse
from pathlib import Path
import hashlib
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_paths import advance
from cascade_test import endpoint,WORK,save_json,symbols
from cascade_fit import ORDER,clock,feedhash
from cascade_data import challenge,DECODE
from pulse_pair import cases

METHODS = ("one","top","uniform")
MODES = tuple(s+m for s in METHODS for m in ("","_matched"))
PANELS = ("S","1")


def kept(paths,mode,group,gen):
    b,n,_ = paths.shape
    method = mode.split("_")[0]
    matched = mode.endswith("_matched")
    assert method in METHODS and b%group==0
    if method=="uniform":
        score = torch.rand((b//group,n,n),generator=gen)
    else:
        score = paths.abs()
    score.diagonal(dim1=1,dim2=2).fill_(-1.)
    k = 1 if method=="one" else round(.1*(n-1))
    ind = score.topk(k,dim=-1).indices
    if method=="uniform":
        ind = ind.repeat_interleave(group,dim=0)
    vals = paths.gather(2,ind)
    own = paths.diagonal(dim1=1,dim2=2)
    external = paths.clone()
    external.diagonal(dim1=1,dim2=2).zero_()
    if matched:
        base = external.abs().sum(-1,keepdim=True)
        norm = vals.abs().sum(-1,keepdim=True)
        val = vals / torch.where(norm>0,norm,torch.ones_like(norm))
        vals = val*base
    return own,vals,external,ind


def subtract(paths,mode,group,gen):
    _,vals,other,_ = kept(paths,mode,group,gen)
    return other.sum(-1)-vals.sum(-1)


@torch.no_grad()
def run(net,t,seed,panel):
    group = 2 if panel=="S" else 3
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    pred = {}
    residual = []
    p = net.physical()
    for i in range(0,len(t.y),96):
        x = torch.from_numpy(t.x[:t.end+DECODE+1,i:i+96])
        u = net.drive(x)
        state = net.zero(x[0])
        c = state[1] is not None

        def symmetric(s):
            if s[1] is not None:
                residual.append((s[1]-s[1].transpose(1,2)).abs().amax())

        for e in u[:t.start]:
            state = net.step(state,e,p)
            symmetric(state)
        for mode in ("full",)+MODES+(("still","cross") if c else ()):
            gen = torch.Generator().manual_seed(346721+seed*10000+5000*(panel=="S")+i//group)
            st = state
            for e in u[t.start:]:
                if mode=="full":
                    st = net.step(st,e,p)
                    symmetric(st)
                elif mode in ("still","cross"):
                    v,m = net.step(st,e,p)
                    if mode=="still":
                        m = state[1]
                    else:
                        # Only self histories can change in this condition.
                        a = state[1].clone()
                        a.diagonal(dim1=1,dim2=2).copy_(m.diagonal(dim1=1,dim2=2))
                        m = a
                    st = v,m
                else:
                    def cut(paths,label):
                        return subtract(paths,label,group,gen)
                    st,_ = advance(net,st,e,p,mode,withdraw=cut)
            out = net.read(st,p)
            assert torch.isfinite(out).all()
            pred.setdefault(mode,[]).append(out.argmax(1))
    return dict(inputs=h.hexdigest(),gold=symbols(t.y),
                symmetry=float(torch.stack(residual).amax()) if residual else None,
                answer={k:symbols(torch.cat(v)) for k,v in pred.items()})


def inspect(name,tag):
    net,meta = endpoint(name,"cpu",tag)
    seed = int(name[1])
    sections = {p:run(net,(challenge if p=="S" else cases)(seed,p),seed,p) for p in PANELS}
    save_json(WORK/f"CAR_{tag}_{name}_result.json",dict(meta=meta,panels=sections))
    print(clock(),tag,name,"strongest routes recorded")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=ORDER)
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    for name in a.names:
        inspect(name,a.source)
