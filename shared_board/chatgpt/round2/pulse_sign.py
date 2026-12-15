"""CAS. The size of the sum and the direction of the sum need not come from the same inputs."""
from pathlib import Path
import argparse
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_exit import advance,external,selected,PANELS,ORDER,WORK,save_json,clock,build,symbols,endpoint

SETS = ("one","top")
OPS = ("raw","sign","size","mute","rest")
MODES = ("full",)+tuple(a+"_"+k for a in SETS for k in OPS)


def withdrawn(paths,mode):
    # Self contribution, bias and input are left in the normal step.
    a = external(paths)
    count,how = mode.split("_")
    if count=="one":
        first = a.abs().argmax(2,keepdim=True)
        y = a.gather(2,first).squeeze(-1)
    else:
        assert count=="top"
        kept = selected(a,"in")
        if how=="raw":
            # Same arithmetic including summation order as CAV.
            return (a-kept).sum(2)
        y = kept.sum(2)
    x = a.sum(2)
    if how=="rest":
        return y
    if how=="raw":
        return x-y
    if how=="sign":
        # If y is zero, the original input wins the sign tie.
        return torch.where((x*y)<0,x+x,0.)
    if how=="mute":
        return torch.where((x*y)<0,x,0.)
    assert how=="size"
    return x-torch.where((x*y)<0,-y,y)


@torch.inference_mode()
def read(net,seed,p,short=False):
    t,data = build(seed,p)
    par = net.physical()
    out = defaultdict(list)
    for i in range(0,96 if short else len(t.y),96):
        x = torch.from_numpy(t.x[:,i:i+96])
        source = net.zero(x[0])
        signals = net.drive(x)
        for e in signals[:t.end]:
            source = net.step(source,e,par)
        tail = net.drive(torch.tensor([1.,0.,0.,0.])[:,None,None]*x[t.end])
        assert len(tail)==4
        for mode in MODES:
            state = source
            for e in tail:
                if mode=="full":
                    state = net.step(state,e,par)
                else:
                    state,_ = advance(net,state,e,par,mode,withdraw=withdrawn)
            z = net.read(state,par)
            assert torch.isfinite(z).all()
            out[mode].append(z.argmax(-1))
    data["answer"] = {k:symbols(torch.cat(v)) for k,v in out.items()}
    return data


def inspect(n,tag):
    net,m = endpoint(n,"cpu",tag)
    data = {p:read(net,int(n[1]),p) for p in PANELS}
    save_json(WORK/f"CAS_{tag}_{n}_result.json",dict(meta=m,panels=data))
    print(clock(),tag,n,"sign and size recorded",flush=True)


def check():
    from cascade_model import make
    # The strongest external input is +5, its three neighbours total -9.
    t = torch.zeros(3,80,80)
    t[:,0,0] = 1000.
    t[0,0,1:5] = torch.tensor([5.,-3.,-3.,-3.])
    t[1,0,1:4] = torch.tensor([-6.,3.,3.])
    for k,want in zip(OPS,(5.,4.,-5.,0.,-9.),strict=True):
        x = external(t).sum(-1)-withdrawn(t,"one_"+k)
        assert x[0,0]==want and x[2,0]==0.
        if k=="size":
            assert x[1,0]==-6.
    g = torch.Generator().manual_seed(91021)
    for n in (58,80):
        m = torch.randn(32,n,n,generator=g)
        x = external(m).sum(-1)
        for label in SETS:
            def result(mode):
                return x-withdrawn(m,label+"_"+mode)
            y = result("raw")
            torch.testing.assert_close(y+result("rest"),x,atol=.00002,rtol=.00002)
            torch.testing.assert_close(result("sign").abs(),x.abs())
            torch.testing.assert_close(result("size").abs(),y.abs(),atol=.00002,rtol=.00002)
            assert torch.equal(result("sign").sign(),y.sign())
            assert torch.equal(result("size").sign(),x.sign())
            assert torch.equal(result("mute"),torch.where((x*y)<0,0.,x))
    for arm in "CFG":
        net = make(arm,1)
        for p in PANELS:
            z = read(net,1,p,True)
            assert set(z["answer"])==set(MODES)
    print("Synthetic signs, ties, absent currents, sums and all model paths checked")


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names",nargs="+",choices=ORDER+["check"])
    a.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    opt = a.parse_args()
    torch.set_num_threads(1)
    for n in opt.names:
        if n=="check":
            check()
        else:
            inspect(n,opt.source)
