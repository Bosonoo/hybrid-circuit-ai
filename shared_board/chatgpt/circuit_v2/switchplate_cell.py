"""SWITCHPLATE. A temporary return from a requested consequence to a word in this message.

Only continuous currents from the current owner surface, plus existing state.
No episode identity, list of switches, split marker or tool labels at inference.
"""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
import bookcloth_cell as inherited
from loom_cell import ADDR,FEATURE,BITS,BOUND,WINDOW

H=32
K=12
WIDTH=inherited.WIDTH
VARIANTS=("base","read","hold","both","sham","pooled","swap","single")
ARMS=("steady","vary","guide")
TOTAL=(5*FEATURE+1)*H + (H+1)*H + (H+1)*(3+2*K) + (2*H+1)*3 + 2*WINDOW+1


class Contact(nn.Module):
    """No extra persistent positions or memory matrix. Soft decisions at the existing owner edge."""
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(FEATURE*5,H)
        self.mix=nn.Linear(H,H)
        self.posts=nn.Linear(H,3+2*K)
        self.open=nn.Linear(2*H,3)
        self.gap=nn.Parameter(torch.zeros(2*WINDOW+1))
        s=torch.arange(BOUND)
        d=s[None,:]-s[:,None]
        self.register_buffer("index",d.clamp(-WINDOW,WINDOW)+WINDOW,persistent=False)
        self.register_buffer("near",(d.abs()<=WINDOW)&d.ne(0),persistent=False)
        with torch.no_grad():
            # Ensure neutral behaviour before learning. All three logits get gradients.
            self.open.weight.zero_()
            self.open.bias.copy_(torch.tensor([1.,0.,0.]))
        assert sum(p.numel()for p in self.parameters())==TOTAL

    def forward(self,seen,mode="both"):
        x,v,valid=seen
        n,t,_=x.shape
        h=self.local(F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)).tanh()
        h=h+self.mix(h).tanh()
        part=self.posts(h)
        start,source,target=part[:,:,:3].unbind(-1)
        left,right=part[:,:,3:].chunk(2,-1)
        route=self.open(torch.cat(((h*valid[:,:,None]).sum(1)/valid.sum(1,True),
                                    h.masked_fill(~valid[:,:,None],-1.e4).amax(1)),1))
        # One bounded distribution from each site to a neighbour or no link.
        edge=source[:,:,None]+target[:,None,:]+(left@right.transpose(1,2))/math.sqrt(K)
        candidates=valid[:,None,:]&valid[:,:,None]&self.near[:t,:t]
        e=(edge+self.gap[self.index[:t,:t]]).masked_fill(~candidates,-1.e4)
        scores=F.pad(e,(0,1),value=0.)
        p=scores.softmax(2)[:,:,:t]
        start=start.masked_fill(~valid,-1.e4)
        want=start.softmax(1)
        keys=v[:,:,:ADDR]/math.sqrt(ADDR)
        # Match chosen site to the other sites by spelling, without itself.
        # Only addresses in the current message compete. No visible labels.
        agree=(keys@keys.transpose(1,2)).clamp(0.,1.).square().square()
        agree=agree.masked_fill(torch.eye(t,device=x.device,dtype=torch.bool),0.)
        votes=(want[:,None]@agree).squeeze(1)
        if mode=="pooled":
            votes=valid*(votes.sum(1,True)/valid.sum(1,True))
        supported=(votes[:,None]@p).squeeze(1)
        if mode=="sham":supported=supported.clone()
        if mode=="swap":
            # Examiner only. Opposing goals have different response lengths.
            # Swap actual word currents after selection, never the indices.
            assert n%2==0
        weight=supported/supported.sum(1,True).clamp_min(1.e-8)
        current=(weight[:,None]@v).squeeze(1)
        if mode=="swap":current=current[torch.arange(n,device=x.device)^1]
        return route,start,scores,supported,current

    @staticmethod
    def levels(route):
        usual,live,cancel=route.softmax(1).split(1,1)
        read=(live-torch.maximum(usual,cancel)).clamp_min(0.)
        keep=(torch.maximum(live,cancel)-usual).clamp_min(0.)
        return read,keep


def apply(floor,bank,current,kind="both"):
    # Ordinary BOOKCLOTH read positions, spelling width and scales.
    address=F.normalize(current[:,:ADDR],dim=1,eps=.0001)
    raw=(address[:,None]@bank).squeeze(1)
    query=F.normalize(raw[:,:ADDR],dim=-1,eps=.0001)
    second=(query[:,None]@bank).squeeze(1)
    if kind=="single":second=raw
    slots=torch.stack((current,raw,second),1)[:,:,ADDR:ADDR+WIDTH*BITS]
    return F.normalize(slots.reshape(len(bank),3*WIDTH,BITS),dim=-1,eps=.05)


def step(floor,layer,net,bank,seen,subject,variant="both"):
    assert variant in VARIANTS
    after,(original,mode),details,post,prior,marks,amount=inherited.contact(
        floor,layer,bank,seen,subject,"both")
    route,start,scores,sites,current=net(seen,variant)
    signal=apply(floor,bank,current,variant)
    read,hold=net.levels(route)
    if variant in ("base","hold"):read=read*0.
    if variant in ("base","read"):hold=hold*0.
    chosen=original+read[:,:,None]*(signal-original)
    saved=after+hold[:,:,None]*(bank-after)
    # Preserve old relay preferences and history. Neither gain can send a word or an event.
    extra=(route,start,scores,sites,current,read,hold,signal)
    return saved,(chosen,mode),details,post,prior,marks,amount,extra
