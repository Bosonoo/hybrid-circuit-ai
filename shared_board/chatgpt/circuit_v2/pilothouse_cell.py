"""One recurrent author. Return the writer's selected relation to an existing electrical spelling contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from torch import nn
import trimtab_cell as trim
import fairlead_cell as speech
from bulkhead_cell import Charge
from pilothouse_cases import ARMS
from streetcar_cell import Actor,Console,COUNT
from threader_cell import POWER,LINKS
from talkback_cell import strength,change
from loom_cell import ADDR,VALUE,BITS
from brocade_verify import WIDTH

EXTRA=1617+65+169+speech.PARAMS
TOTAL=COUNT+EXTRA
assert WIDTH==5 and BITS==32 and ADDR==64 and VALUE==256 and LINKS==(1,2,7,12)
assert EXTRA==8898 and TOTAL==52775357
SCALE=64.


def separate(bank):
    if bank.size(-1)==VALUE:return bank,bank.new_zeros(len(bank),64,64)
    assert bank.shape[1:]==(64,320)
    return bank[:,:,:VALUE].contiguous(),bank[:,:,VALUE:]*SCALE


def combine(bank,reg):
    assert reg.shape==(len(bank),64,64)and reg.abs().max()<=SCALE
    x=torch.cat((bank,reg/SCALE),2)
    y,z=separate(x)
    assert torch.equal(y,bank)and torch.equal(reg,z)
    return x


def offer(old,prime,line,order,steps,raw,mode):
    # The read current, including any termination, competes in the original 17 branches.
    # No argmax over words, text replacement, supplied address, or forced continuation.
    assert mode in ARMS[1:]and line.shape==(4,17)
    zero=old.new_zeros(len(old),1)
    q=strength(order)if mode!="write"else zero
    current=change(prime,line,q)
    if mode!="joint":return old,current,q,zero
    dist=order.softmax(1)
    win=dist.argmax(1)
    top=dist.topk(2,dim=1).values.square()
    share=(top[:,:1]-top[:,1:])*(win>=2)[:,None]
    codes=raw[:,ADDR:ADDR+WIDTH*BITS].reshape(len(old),WIDTH,BITS)
    answer=F.normalize(codes,dim=-1,eps=.05)
    yes=(steps>0)[:,None]
    aim=torch.where(yes,line[2:3],line[0:1])
    pulse=torch.lerp(current,POWER*aim,share)
    part=old[:,WIDTH:2*WIDTH]
    active=torch.lerp(part,answer,(share*yes)[:,:,None])
    sig=torch.cat((old[:,:WIDTH],active,old[:,2*WIDTH:]),1)
    assert sig.isfinite().all()and sig.abs().max()<=1.0001 and pulse.abs().max()<=POWER
    return sig,pulse,q,share


def quality():
    return nn.Sequential(nn.Linear(12,12),nn.Tanh(),nn.Linear(12,1))


class Link(Console):
    def signals(self,net,layer,bank,features,past):
        cache,reg=separate(bank)
        original=self.variant=="parent"
        if original:
            r=super().signals(net,layer,cache,features,past)
            after=r[0]
        else:
            r,update,_=self.engine.step(net.floor,layer,net.switchplate,cache,features,past,reg,"weight")
            after=combine(r[0],update)
        _,(old,mode),details,subject,prime,marks,gain,telemetry=r
        obs=speech.observe(layer,features,cache)
        order,rank,site,address,tape,evidence,hops,cost,raw=speech.retrieve(
            self.command,lambda x:self.finish(x).squeeze(-1),obs,cache,features)
        if original:
            a=b=old.new_zeros(len(bank),1)
            signals=old
        else:
            signals,prime,a,b=offer(old,prime,layer.line,order,hops,raw,self.variant)
        # Transient examiner output only. Nothing from this attribute is read back by a policy.
        self.sample=(order,rank,site,tape,evidence,hops,cost,raw,a,b)
        return after,(signals,mode),details,subject,prime,marks,gain,telemetry


def sections(f):
    return {k:tuple(p.clone()for p in pair)for k,pair in trim.original(f).items()}


@torch.no_grad()
def inject(floor,parameters):
    earlier=sections(floor)
    assert earlier.keys()==parameters.keys()
    for k in earlier:
        u=getattr(floor,k)
        for v,x in zip((u.weight,u.bias),parameters[k],strict=True):
            row=v[int(k=="saline"):]
            assert x.shape==row.shape and x.dtype==row.dtype and x.isfinite().all()
            row.copy_(x)
    return earlier


def count(doc):
    n=sum(t.numel()for q in doc["write"].values()for t in q)
    assert n==1617
    return n+sum(x.numel()for k in ("charge","quality","command")for x in doc[k].values())


@torch.no_grad()
def connect(actor,doc,arm):
    # The caller supplies a fresh uncoupled instance each time. The original contacts are retained
    # for interpolation. Parent bypasses all new influence and is independently verified.
    assert arm in ARMS and count(doc)==EXTRA
    author=Link(actor.author,"both")
    author.command=speech.Decide()
    author.finish=quality()
    detector=Charge("words")
    for k,obj in (("charge",detector),("command",author.command),("quality",author.finish)):
        obj.load_state_dict(doc[k],strict=True)
        obj.eval().requires_grad_(False)
    author.variant=arm
    if arm!="parent":
        old=inject(author.net.floor,doc["write"])
        author.engine=trim.System(detector,old)
    return Actor(author,actor.hand,actor.port)


def unit():
    torch.manual_seed(7129652)
    v=torch.zeros(5,15,32)
    z=torch.zeros(5,17)
    line=torch.eye(17)[list(LINKS)]
    first=torch.arange(5)
    decision=F.one_hot(torch.tensor([0,1,2,3,3]),4).float()*100.
    raw=torch.ones(5,256)
    y,p,a,b=offer(v,z,line,decision,torch.tensor([0,0,1,4,0]),raw,"joint")
    assert torch.equal(p[0],z[0])and torch.equal(y[[0,1,4]],v[[0,1,4]])
    assert (p[1:].argmax(1)==torch.tensor([1,7,7,1])).all()
    assert torch.allclose(y[2:4,5:10].norm(dim=-1),torch.ones(2,5))
    assert not y[:,:5].count_nonzero()and not y[:,10:].count_nonzero()
    y,p,_,_=offer(v,z,line,torch.zeros_like(decision),first,raw,"joint")
    assert torch.equal(p,z)and torch.equal(y,v)
    x=torch.rand(5,64,256)
    w,r=separate(x)
    assert torch.equal(w,x)and r.count_nonzero()==0
    combine(x,torch.randn_like(r))
    print("PILOTHOUSE register parity, current amplitude, tie, quiet and channel checks",TOTAL)


if __name__=="__main__":unit()
