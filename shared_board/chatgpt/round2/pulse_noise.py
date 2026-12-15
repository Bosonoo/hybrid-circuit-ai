"""CAQ. Effect of a single voltage disturbance while waiting for the other clue."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_time import build, PAIRS, ORDER, endpoint, WORK, save_json, symbols
from cascade_model import make

LEVELS = {"trace":1e-7,"tiny":1e-6,"small":.01,"loud":.1}
TICKS = (0,1,3,6,11,12,15,24,48)
COUNT = 3*PAIRS


def directions(seed):
    rng = np.random.default_rng([932617,seed])
    sign = 2*rng.integers(2,size=(PAIRS,27),dtype=np.int8)-1
    digest = hashlib.blake2b(sign.tobytes(),digest_size=12).hexdigest()
    return torch.from_numpy(sign).double().repeat_interleave(3,dim=0)/(27**.5),digest


def rms(a):
    return a.flatten(2).square().mean(-1).sqrt()


def summary(t):
    assert torch.isfinite(t).all() and (t>=0).all()
    s = t.sort()[0]
    return [s[int(len(s)*p)].item() for p in (.5,.95)]


def assess(h,m):
    assert (h[0]>0).all()
    ratios = h/h[:1]
    steps = [TICKS.index(i) for i in (0,3,6,11)]
    repeated = (h[steps[1:]]>=1.5*h[steps[:-1]]).all(0)
    return dict(node=[summary(row) for row in ratios],base=summary(h[0]),
                links=[summary(row) for row in m] if m is not None else [],
                amplified=[int((row>=10).sum()) for row in ratios],
                growth=int(repeated.sum()))


@torch.no_grad()
def run(net,seed,short=False):
    t,rec = build(seed,"12")
    assert t.end==t.start+13 and not t.x[t.start+1:t.end].any()
    assert len(t.y)==COUNT and not t.x[t.end+1:].any()
    direction,rec["disturbance"] = directions(seed)
    amps = torch.tensor([0.,*LEVELS.values()],dtype=torch.float64)
    levels = len(amps)
    batch = 24
    net = net.double()
    flags = net.physical()
    decisions,volts,links = [],[],[]
    assert COUNT%batch==0
    for i in range(0,batch if short else COUNT,batch):
        x = torch.from_numpy(t.x[:,i:i+batch]).double()
        current = net.zero(x[0])
        for e in net.drive(x[:t.start+1]):
            current = net.step(current,e,flags)
        current = tuple(q.repeat((levels,)+(1,)*(q.ndim-1)) if q is not None else q for q in current)
        signal = amps[:,None,None]*direction[None,i:i+batch]
        assert torch.allclose(signal.norm(dim=2),amps[:,None].expand(-1,batch))
        on = net.drive(signal.flatten(end_dim=1))
        final = net.drive(x[t.end].repeat(levels,1))
        blank = net.drive(torch.zeros_like(signal).flatten(end_dim=1))
        assert not blank.abs().any()
        readouts,nodes,wires = [],[],[]
        for k in range(1+TICKS[-1]):
            current = net.step(current,on if k==0 else final if k==12 else blank,flags)
            if k in TICKS:
                y = net.read(current,flags)
                assert y.isfinite().all()
                readouts.append(y.argmax(-1).view(levels,batch))
                for arr,values in zip((nodes,wires),current,strict=True):
                    if values is None:
                        continue
                    a = values.unflatten(0,(levels,batch))
                    arr.append(rms(a[1:]-a[:1]))
                if k==15 and (not i or short):
                    direct = net(x)
                    torch.testing.assert_close(y[:batch],direct,rtol=1e-10,atol=1e-10)
                    z = x.clone()
                    z[t.start+1] = signal[-1]
                    torch.testing.assert_close(y[-batch:],net(z),rtol=1e-10,atol=1e-10)
        decisions.append(torch.stack(readouts))
        volts.append(torch.stack(nodes))
        if wires:
            links.append(torch.stack(wires))
    hit = torch.cat(decisions,dim=-1)
    h = torch.cat(volts,dim=-1)
    m = torch.cat(links,dim=-1) if links else None
    rec["series"] = {}
    for j,k in enumerate(["clean",*LEVELS]):
        values = assess(h[:,j-1],m[:,j-1] if m is not None else None) if j else {}
        values["answers"] = [symbols(y) for y in hit[:,j]]
        rec["series"][k] = values
    return rec


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER+["check"])
    a = p.parse_args()
    torch.set_num_threads(1)
    for name in a.names:
        if name=="check":
            for n in ORDER:
                seed = int(n[1])
                q = run(make(n[0],seed),seed,True)
                assert bool(q["series"]["tiny"]["links"])==(n[0]=="C")
            print("All nine untrained trajectory checks passed.")
        else:
            net,meta = endpoint(name,"cpu","CA1R")
            z = run(net,int(name[1]))
            save_json(WORK/f"CAQ_{name}_result.json",dict(meta=meta,tests=z))
            print(name,"perturbations complete")
