"""ARCHWAY. One spatial and temporal choice from word currents and the pre-contact bank."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from archway_cases import FAMILIES,MODES
import marquetry_cell as m
from marquetry_cell import nn,F,torch,FEATURE,ADDR
import loom_cell as v

N=6
H={"rc":48,"gru":56}
PRE={"rc":"return","gru":"gru"}
DIM=12


def size(a):
    u=m.WIDTH[PRE[a]]*2
    k=H[a]
    return (u+FEATURE+1)*k+k+1+(2*k+u+1)*4+(DIM+1)*12+13


PARAMETERS={a:size(a)for a in FAMILIES}
TOTAL={a:PARAMETERS[a]+m.PARAMETERS[PRE[a]]for a in FAMILIES}
assert abs(TOTAL["rc"]-TOTAL["gru"])<=.05*TOTAL["rc"]


def write(bank,addr,prob,values):
    mix=prob@values
    weight=prob.sum(-1,True)
    for _ in range(4):
        residual=mix-(addr@bank)*weight
        bank=(bank+.5*(addr.transpose(1,2)@residual)).clamp(-1.,1.)
    return bank


def sense(gate,x,valid):
    # Same directional sweeps as marquetry_cell.Gate. No second encoder.
    n,t,_=x.shape
    length=valid.sum(1)
    loc=torch.arange(t,device=x.device)
    rev=(length[:,None]-loc-1).clamp_min(0)
    def reverse(v):
        return v.gather(1,rev[:,:,None].expand(-1,-1,v.size(-1)))
    a,b=gate.left(x),gate.right(reverse(x))
    last=torch.cat((a,b),-1).gather(1,(length-1)[:,None,None].expand(n,1,gate.units)).squeeze(1)
    return torch.cat((x,a,reverse(b)),-1),last,valid


def features(raw):
    # No access to history length, step numbers, expected identity or any desired word.
    out=[]
    for y in (raw[...,:ADDR],raw[...,ADDR:ADDR+v.BITS],raw[...,ADDR+v.BITS:]):
        a=y.abs()
        out.extend((a.mean(-1),a.square().mean(-1).sqrt(),a.amax(-1),(a-1.).abs().mean(-1)))
    return torch.stack(out,-1)


def address(addr,site):
    return F.normalize((site.softmax(1)[:,None]@addr).squeeze(1),dim=1,eps=1.e-5)


def chain(bank,q,n=N):
    out=[]
    for _ in range(n):
        raw=(q[:,None,:]@bank).squeeze(1)
        q=F.normalize((3.*raw[:,:ADDR]).tanh(),dim=1,eps=1.e-4)
        out.append(raw)
    return torch.stack(out,1)


class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        u=m.WIDTH[PRE[arm]]*2
        k=H[arm]
        self.local=nn.Linear(FEATURE+u,k)
        self.choose=nn.Linear(k,1)
        self.instruction=nn.Linear(2*k+u,4)
        self.echo=nn.Sequential(nn.Linear(DIM,12),nn.Tanh(),nn.Linear(12,1))
        for x in (self.choose,self.instruction,self.echo[2]):
            nn.init.zeros_(x.weight)
            nn.init.zeros_(x.bias)
        assert sum(a.numel()for a in self.parameters())==PARAMETERS[arm]

    def forward(self,packed):
        x,last,valid=packed
        units=self.local(x).tanh()
        average=(units*valid[:,:,None]).sum(1)/valid.sum(1,True)
        peak=units.masked_fill(~valid[:,:,None],-1.e4).amax(1)
        policy=self.instruction(torch.cat((last,average,peak),1))
        site=(self.choose(units).squeeze(-1)+16.*x[:,:,FEATURE-1]).masked_fill(~valid,-1.e4)
        return policy,site

    def quality(self,x):
        return self.echo(x).squeeze(-1)


def outcome(head,bank,addr,obs):
    action,site=head(obs)
    q=address(addr,site)
    tape=chain(bank,q)
    quality=head.quality(features(tape))
    return action,site,q,tape,quality


def limits(action,tape,quality,kind,donor=None):
    # A constant budget has no stop detector. For a failed first read all
    # controls can abstain using the learned first reading, fixed uses RMS.
    assert kind in MODES
    c=action.argmax(1)
    high=quality>0.
    if kind=="fixed":high=tape[:,:,:ADDR].square().mean(-1).sqrt()>=.55
    count=high.long().cumprod(1).sum(1)
    seen=(count+1).clamp_max(N)
    if kind in ("one","two","six"):
        steps={"one":1,"two":2,"six":6}[kind]
        seen=torch.full_like(count,steps)
        count=seen*high[:,0]
    if kind=="shuffled":
        assert donor is not None
        count,seen=donor
    immediate=(c==2)
    want=(c==3)
    return torch.where(immediate,high[:,0].long(),want*count),torch.where(immediate,1,want*seen)


def select(tape,depth):
    raw=tape[torch.arange(len(depth),device=depth.device),(depth-1).clamp_min(0)]
    return raw*(depth>0)[:,None]


def check():
    torch.set_num_threads(1)
    torch.manual_seed(6007181)
    for a in FAMILIES:
        gate=m.Gate(PRE[a]).eval().requires_grad_(False)
        control=Gate(a)
        x=torch.randn(16,19,FEATURE)
        x[:,:,-1]=torch.rand_like(x[:,:,0])
        mask=torch.arange(19)[None,:]<(torch.arange(16)[:,None]+4)
        addr=F.normalize(torch.randn(16,19,64),dim=-1)
        bank=torch.randn(16,64,256)*.58
        original=bank.clone()
        def trial():
            return outcome(control,bank,addr,sense(gate,x,mask))
        act,site,q,tape,quality=trial()
        assert act.count_nonzero()==quality.count_nonzero()==0
        assert not site.softmax(1)[~mask].count_nonzero()
        opt=torch.optim.Adam(control.parameters(),lr=.004,foreach=False)
        for j in range(2):
            opt.zero_grad(set_to_none=True)
            y,t,_,_,v1=trial()
            loss=F.cross_entropy(y,torch.arange(16)%4)+F.cross_entropy(t,torch.arange(16)%3)
            loss=loss+F.binary_cross_entropy_with_logits(v1,torch.rand_like(v1))
            loss.backward()
            assert control.instruction.weight.grad.abs().sum()>0
            if j:assert control.local.weight.grad.abs().sum()>0 and control.echo[0].weight.grad.abs().sum()>0
            opt.step()
        before=trial()
        x[~mask]=91.
        assert all(torch.equal(v,z)for v,z in zip(before,trial(),strict=True))
        assert torch.equal(bank,original)
        act=torch.eye(4)[torch.arange(16)%4]
        strength=(torch.arange(16)[:,None]%7-torch.arange(N)[None,:]).float()
        count,seen=limits(act,tape,strength,"learn")
        for k in range(16):
            p=(k%7 if k%4==3 else int(k%4==2 and k%7>0))
            tries=(min(6,k%7+1)if k%4==3 else int(k%4==2))
            assert p==int(count[k])and tries==int(seen[k])
        print("ARCHWAY",a,PARAMETERS[a],TOTAL[a],"blank, padding, gated continuation and gradients")


if __name__=="__main__":check()
