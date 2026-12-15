"""PW1. Only one pulse circuit state survives a message."""
from pathlib import Path
import argparse
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_circuit import (State,WIDTH,EMBED,LINES,A,V,CLOCK,OUT,CODES,Charge,Recurrent,Mixed,size)
from world_units import Q,Codec,Pool
from world_fit import fit,validate,setup,clock,digest,UPDATES
from word_voltage import ARMS,INPUT,make as voltage

NAMES = tuple(a+str(s) for s in (1,2,3) for a in ARMS)
TAG = "PW1"
STEPS = UPDATES
PROBES = ("early","hold","low")


class Whole(nn.Module):
    """DW1's within-message functions. Neither carries information across turns."""
    hear = Mixed.hear
    forward = Mixed.forward
    reply = Mixed.reply
    probe = ""

    def __init__(self,arm,seed):
        super().__init__()
        self.arm = arm
        self.family = "C" if arm in "CF" else "G"
        cls = Charge if self.family=="C" else Recurrent
        torch.manual_seed(537513+seed)
        local = CODES[self.family]
        self.sense = nn.Embedding(V,EMBED,padding_idx=0)
        self.parts = cls(3*EMBED,local,fast=True)
        self.combine = nn.Linear(2*local+EMBED,WIDTH)
        self.project = nn.Linear(WIDTH,INPUT)
        self.clock = nn.Parameter(torch.randn(A,CLOCK)*.65)
        self.speak = cls(LINES+CLOCK,OUT,feedback=True,fast=True)
        self.emit = nn.Linear(OUT,V)
        self.pulsecore = voltage(arm,seed)
        del self.pulsecore.answer
        self.nodes = self.pulsecore.width
        self.live = arm in "CP"
        self.message = nn.Linear(WIDTH+self.nodes,LINES)

    def physical(self):
        return self.parts.physical(),self.pulsecore.physical(),self.speak.physical()

    def rest(self,n):
        v = self.clock.new_zeros((n,self.nodes))
        return State(v,v.new_zeros(n,self.nodes if self.live else 0,self.nodes))

    def step(self,v,m,x,p):
        if self.live:
            return self.pulsecore.step((v,m),x,p)
        if self.family=="G":
            # Manual single step of the exact plain GRU control.
            r = self.pulsecore.rnn
            i,j,k = F.linear(x,r.weight_ih_l0,r.bias_ih_l0).chunk(3,-1)
            h,g,a = F.linear(v,r.weight_hh_l0,r.bias_hh_l0).chunk(3,-1)
            target = (k+(i+h).sigmoid()*a).tanh()
            return torch.lerp(target,v,(j+g).sigmoid()),m
        return self.pulsecore.step((v,None),x,p)[0],m

    def features(self,v,p):
        return (v*p[1]).tanh() if self.family=="C" else v

    def listen(self,x,state=None,params=None,cut=""):
        b,t,j = x.shape
        assert j==Q and cut in ("","links","cells","both")
        assert not self.probe or (not cut and not self.training and self.probe in PROBES)
        params = self.physical() if params is None else params
        if state is None:
            state = self.rest(b)
        content = self.hear(x,params[0])
        active = x[:,:,0].ne(0)
        unit = F.normalize(self.project(content),dim=-1,eps=1.e-7)
        signal = self.pulsecore.drive(unit)
        p = params[1]
        blank = torch.zeros_like(signal[:,0])
        v,m = state
        readings = []
        for i in range(t):
            u = v if cut not in ("cells","both") else torch.zeros_like(v)
            h = m if cut not in ("links","both") else torch.zeros_like(m)
            z,g = self.step(u,h,signal[:,i],p)
            first = z
            for _ in range(3):
                z,g = self.step(z,g,blank,p)
            if self.probe=="early":
                obs = first
            elif self.probe:
                # Apply strength before projection and its saturation.
                a = self.pulsecore.drive(unit[:,i]*(.25 if self.probe=="low" else 1.))
                obs,w = u,h
                for _ in range(4):
                    obs,w = self.step(obs,w,a,p)
            else:
                obs = z
            readings.append(self.features(obs,p))
            v = torch.where(active[:,i,None],z,v)
            if self.live:
                m = torch.where(active[:,i,None,None],g,m)
        raw = torch.cat((content,torch.stack(readings,1)),dim=-1)
        return self.message(raw).tanh(),State(v,m)


def make(n):
    assert n in NAMES
    return Whole(n[0],int(n[1]))


make.allowed = NAMES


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


def check(device,graph):
    for s in "123":
        models = [make(arm+s) for arm in ARMS]
        sizes = list(map(size,models))
        assert max(sizes)/min(sizes)<1.01
        a,b = models[:2]
        assert digest(a.state_dict())==digest(b.state_dict())
    for arm in ARMS:
        parity(arm+"1",device)
    validate(device,graph,make,("C1","G1","F1","P1"))
    print("All four checks passed",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=["check"]+list(NAMES))
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    x = parser.parse_args()
    setup()
    graph = x.device=="cuda"
    if x.names==["check"]:
        check(x.device,graph)
    else:
        c = Codec()
        for n in x.names:
            print(clock(),TAG,n,"starting",flush=True)
            fit(n,c,Pool(c,int(n[1])),x.device,graph,TAG,STEPS,make,3.)
