"""PW1R. A voltage-dependent local response at both ends of a wire."""
import argparse
import math
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_model import Cascade
from word_voltage import PlasticControl
from pulse_world import (make as base,ARMS,NAMES,STEPS,fit,setup,validate,digest,
                         size,clock,Codec,Pool,V,Q,INPUT,PROBES)
from lessons import WORK,load_json

TAG = "PW1R"
ROOTS = WORK/(TAG+"_initial.pt")
NEW = "pulsecore.sensitivity"


def change(u,sensor,old,m,sensitivity,flat):
    """Each endpoint knows only its own currents. Pair update follows PW1."""
    if not flat:
        bias,a,b,c,d,e = sensitivity.unbind()
        z = (math.log(2.) + bias + a*sensor + b*sensor.abs()
             + c*old + d*u + e*u.abs())
        u = u*(1.5*z.sigmoid())
    event = .42*u.unsqueeze(2)*u.unsqueeze(1)
    return .995*(1.-event.abs())*m+event


class WriteCircuit(Cascade):
    flat = False

    def __init__(self):
        super().__init__(True)
        self.sensitivity = nn.Parameter(torch.zeros(6,self.width))

    def step(self,state,sensor,params):
        v,m = state
        keep,gain,div,fixed,variable = params
        sent = (gain*v).tanh()
        recurrent = torch.bmm(fixed+variable*m,sent[:,:,None]).squeeze(-1)
        target = sensor*div+recurrent
        z = keep*v+(1.-keep)*target
        u = (4.*(target-v)).tanh()
        return z,change(u,sensor,sent,m,self.sensitivity,self.flat)


class WriteGRU(PlasticControl):
    flat = False

    def __init__(self):
        super().__init__()
        self.sensitivity = nn.Parameter(torch.zeros(6,self.width))

    def step(self,state,sensor,params):
        v,m = state
        wx,wh,gain = params
        i,j,k = F.linear(sensor,wx,self.offset).chunk(3,1)
        r,z,h = F.linear(v,wh).chunk(3,1)
        reset = (i+r).sigmoid()
        keep = (j+z).sigmoid()
        sent = (3.*v).tanh()
        memory = torch.bmm(m,sent.unsqueeze(2)).squeeze(2)
        target = (k+reset*(h+self.inside+gain*memory)).tanh()
        u = (4.*(target-v)).tanh()
        own = (k-self.offset[2*self.width:]).tanh()
        return keep*v+(1.-keep)*target,change(u,own,sent,m,self.sensitivity,self.flat)


def make(n):
    model = base(n)
    if model.live:
        core = (WriteCircuit if n[0]=="C" else WriteGRU)()
        del core.answer
        missing = core.load_state_dict(model.pulsecore.state_dict(),strict=False)
        assert missing.missing_keys==["sensitivity"] and not missing.unexpected_keys
        model.pulsecore = core
    return model


make.allowed = NAMES


def without_gain(model):
    return {k:v for k,v in model.state_dict().items() if k!=NEW}


def initial():
    # Only the tensors stored before any optimizer step are copied.
    bundle = {}
    for n in NAMES:
        item = torch.load(WORK/f"PW1_{n}.pt",weights_only=True,map_location="cpu")
        m = item["meta"]
        assert m==load_json(WORK/f"PW1_{n}_train.json") and m["name"]==n and m["tag"]=="PW1"
        b = item["initial"]
        assert digest(b)==m["model_parent"]!=m["model_hash"]
        base(n).load_state_dict(b,strict=True)
        bundle[n] = dict(old=m["model_parent"],tensors=b)
    with ROOTS.open("xb") as f:
        torch.save(bundle,f)
    begin = prepared()
    for n in NAMES:
        assert digest(without_gain(begin(n)))==bundle[n]["old"]
    print("Twelve sets of exact starting tensors checked.")


def prepared():
    roots = torch.load(ROOTS,weights_only=True,map_location="cpu")
    assert set(roots)==set(NAMES)
    def begin(n):
        net = make(n)
        old = roots[n]
        assert set(old)=={"tensors","old"} and digest(old["tensors"])==old["old"]
        info = net.load_state_dict(old["tensors"],strict=False)
        assert not info.unexpected_keys and info.missing_keys==([NEW] if net.live else [])
        assert digest(without_gain(net))==old["old"]
        assert not net.live or not net.pulsecore.sensitivity.count_nonzero()
        return net
    begin.allowed = NAMES
    return begin


@torch.no_grad()
def direct(device):
    trained = prepared()
    for s in "123":
        models = [trained(arm+s) for arm in ARMS]
        sizes = list(map(size,models))
        assert max(sizes)/min(sizes)<1.01
        assert digest(without_gain(models[0]))==digest(models[1].state_dict())
        for model,arm in zip(models,ARMS,strict=True):
            orig = base(arm+s)
            orig.load_state_dict(without_gain(model))
            assert size(model)-size(orig)==(480 if model.live else 0)
            if not model.live:
                continue
            model,orig = model.to(device).eval(),orig.to(device).eval()
            q = torch.randint(3,V,(4,7,Q),device=device)
            ref = orig(q)
            def verify(v):
                torch.testing.assert_close(v[0],ref[0],rtol=.0003,atol=.0003)
                for a,b in zip(v[1],ref[1],strict=True):
                    torch.testing.assert_close(a,b,rtol=.0003,atol=.0003)
            verify(model(q))
            core = model.pulsecore
            core.sensitivity.normal_(0.,1.)
            z,state = model(q)
            assert state.links.abs().max()<=1 and state.cells.abs().max()<=1
            assert (state.links-ref[1].links).abs().max()>.001 and (z-ref[0]).abs().max()>.001
            core.flat = True
            verify(model(q))
            core.flat = False
            # No transient at an endpoint leaves only the passive loss.
            u,r,t = torch.randn(3,5,80,device=device).tanh().unbind(0)
            u[:,2] = 0.
            h = torch.randn(5,80,80,device=device).tanh()
            b = change(u,r,t,h,core.sensitivity,False)
            assert b.abs().max()<=1
            for j in (1,2):
                assert torch.equal(b.select(j,2),.995*h.select(j,2))
        print("Exact starts, initial outputs and local intervention",s,sizes,flush=True)


def check(device,graph):
    direct(device)
    for arm in ARMS:
        parity(arm+"1",device)
    validate(device,graph,prepared(),("C1","G1","F1","P1"))
    print("Local circuit and GRU checks passed",flush=True)


@torch.no_grad()
def parity(n,device):
    model = make(n).to(device).eval()
    q = torch.randint(3,V,(4,7,Q),device=device)
    state = model.rest(4)
    f = model.physical()
    line = model.hear(q,f[0])
    unit = F.normalize(model.project(line),dim=-1,eps=1.e-7)
    torch.testing.assert_close(unit.norm(dim=2),torch.ones_like(unit[:,:,0]))
    v,m = model.pulsecore.zero(q.float())
    init = digest(model.state_dict())
    seen = {}
    for cut in ("",*PROBES):
        model.probe = cut
        y,s = model(q,state,f)
        a = torch.stack([z for z in unit.unbind(1)],1)
        rows = []
        v,m = model.pulsecore.zero(q.float())
        for j in range(q.shape[1]):
            ordinary = torch.zeros(4,len(q),INPUT,device=device)
            ordinary[0] = a[:,j]
            changed = ordinary.clone()
            if cut in ("hold","low"):
                changed[:] = a[:,j]*(.25 if cut=="low" else 1.)
            def play(pattern):
                b = (v,m)
                for pulse in model.pulsecore.drive(pattern):
                    b = model.pulsecore.step(b,pulse,f[1])
                return b
            raw = play(changed[:1] if cut=="early" else changed)[0]
            v,m = play(ordinary)
            rows.append(model.features(raw,f[1]))
        h = model.message(torch.cat((line,torch.stack(rows,1)),dim=-1)).tanh()
        torch.testing.assert_close(y,model.reply(h,f[2]),atol=.00015,rtol=.001)
        torch.testing.assert_close(v,s.cells,atol=.00015,rtol=.001)
        if model.live:
            torch.testing.assert_close(m,s.links,atol=.00015,rtol=.001)
            assert m.abs().max()<=1
        else:
            assert s.links.numel()==0
        assert s.cells.abs().max()<=1
        seen[cut] = (digest(s._asdict()),digest(dict(y=y)))
    assert len({v[0] for v in seen.values()})==1 and len({v[1] for v in seen.values()})==4
    assert init==digest(model.state_dict())
    print(n,size(model),sum(v.numel() for v in model.rest(1)),"pulse replay checked",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=["roots","check",*NAMES])
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    x = parser.parse_args()
    setup()
    graph = x.device=="cuda"
    if x.names==["roots"]:
        initial()
    elif x.names==["check"]:
        check(x.device,graph)
    else:
        c = Codec()
        begin = prepared()
        for n in x.names:
            print(clock(),TAG,n,"starting",flush=True)
            fit(n,c,Pool(c,int(n[1])),x.device,graph,TAG,STEPS,begin,3.)
