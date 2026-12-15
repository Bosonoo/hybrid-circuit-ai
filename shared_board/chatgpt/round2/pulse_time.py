"""CAT. Read the untouched process over time without feeding answers back."""
from pathlib import Path
import argparse
import sys
import hashlib
import torch
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rejoin import ORDER,WORK,clock,save_json,endpoint,feedhash,symbols,challenge,cases
from cascade_data import DECODE,PAIRS

TIMES = (0,1,2,3,4,6,12,24,48,96)
PANELS = ("S","1","12")


def build(seed,p):
    t = (challenge if p=="S" else cases)(seed,p)
    assert not t.x[t.end+1:].any() and t.end-t.start==(0 if p=="S" else 1+int(p))
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    return t,dict(inputs=h.hexdigest(),gold=symbols(t.y))


@torch.no_grad()
def read(net,seed,p,short=False):
    t,data = build(seed,p)
    params = net.physical()
    out = defaultdict(list)
    for i in range(0,96 if short else len(t.y),96):
        x = torch.from_numpy(t.x[:,i:i+96])
        state = net.zero(x[0])
        series = net.drive(x)
        silent = net.drive(torch.zeros_like(x[0]))
        for e in series[:t.end]:
            state = net.step(state,e,params)
        for k in range(max(TIMES)+1):
            state = net.step(state,silent if k else series[t.end],params)
            if k in TIMES:
                z = net.read(state,params)
                assert torch.isfinite(z).all()
                out[str(k)].append(z.argmax(-1))
                if k==DECODE and i==0:
                    torch.testing.assert_close(z,net(x[:t.end+1+DECODE]),atol=.0004,rtol=.0004)
    data["answer"] = {k:symbols(torch.cat(v)) for k,v in out.items()}
    return data


def inspect(name,tag):
    net,meta = endpoint(name,"cpu",tag)
    panels = {p:read(net,int(name[1]),p) for p in PANELS}
    save_json(WORK/f"CAT_{tag}_{name}_result.json",dict(meta=meta,panels=panels))
    print(clock(),tag,name,"ordinary replies recorded")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER+["check"])
    p.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    a = p.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        if n=="check":
            from cascade_model import make
            for item in ORDER:
                for k in PANELS:
                    b = read(make(item[0],int(item[1])),int(item[1]),k,True)
                    assert len(b["answer"])==len(TIMES)
            print("All untrained timings checked.")
        else:
            inspect(n,a.source)
