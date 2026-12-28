"""OVERRULE. Learn how much a repeated word should change the decision to reply."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_cell import Task as Earlier,torch,F,train_loss,H,FEATURE,WIDTH,PARAMS
from overrule_cases import ARMS
from torch import nn
ACTIVE=291+144


def retrieve(x,current,valid,arm):
    words=F.normalize(x[:,:,:32],dim=2,eps=1.e-5)*valid[:,:,None]
    t=x.size(1)
    site=torch.arange(t,device=x.device)
    dt=site[None,:]-site[:,None]
    right=.5**dt.clamp_min(0)*(dt>0)
    # Column j is a later possible reminder. Row i is an earlier occurrence.
    age=(valid.sum(1)[:,None]-1-site).clamp_min(0)
    recent=((.5**age)*valid)[:,None,:]
    position=(dt>0)*recent*valid[:,:,None]
    match=(words@words.transpose(1,2)).clamp(0.,1.).pow(8)
    weight=(position*match).sum(2)
    decay=position.sum(2)
    def read(a,v):
        return ((a[:,None,:]@v)/a.sum(1)[:,None,None].clamp_min(1.)).squeeze(1)
    later=right@current
    earlier=right.T@current
    modes=(read(weight,later),read(decay,later),read(weight,earlier))
    return modes[1 if arm=="clock"else 2 if arm=="back"else 0]


class Task(Earlier):
    def __init__(self,arm):
        super().__init__("bound")
        assert arm in ARMS
        self.study=arm
        self.gain=nn.Linear(H,3,bias=False)
        nn.init.zeros_(self.gain.weight)
        self.requires_grad_(False)
        for module in (self.intent,self.gain):module.requires_grad_(True)
        assert sum(p.numel()for p in self.parameters()if p.requires_grad)==ACTIVE

    def forward(self,obs,cut=False):
        x,_,valid=obs
        active=valid.unsqueeze(-1)
        t=x.size(1)
        z=self.local(x).tanh()*active
        a,b=z.chunk(2,-1)
        past=self.steps[:t,:t]
        pair=torch.cat((past@a,past.T@b),-1)*z.roll(H//2,2)
        current=z+2.*pair
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~active,-1.e4).amax(1)
        side=retrieve(x,current,valid,self.study)
        opening=self.intent(torch.cat((peak,average),1))
        policy=(opening if cut else opening+self.gain(side)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        return torch.cat((policy[:,:2],policy[:,2:]+relation),1),rank


def check():
    torch.set_num_threads(1)
    torch.manual_seed(573)
    parent=Earlier("bound")
    valid=torch.arange(13)[None,:]<torch.tensor([13,6,11,9])[:,None]
    a=torch.randn(4,13,WIDTH)
    a[:,5]=a[:,1]
    obs=(a,None,valid)
    original=parent(obs)
    y=torch.tensor([2,3,1,0])
    for arm in ARMS:
        net=Task(arm)
        init=net.load_state_dict(parent.state_dict(),strict=False)
        assert init.missing_keys==["gain.weight"]and not init.unexpected_keys
        assert all(torch.equal(x,t)for x,t in zip(net(obs),original,strict=True))
        before={k:x.clone()for k,x in net.state_dict().items()}
        action,rank=net(obs)
        F.nll_loss(action,y).backward()
        for k,p in net.named_parameters():
            assert (p.grad is not None)==p.requires_grad
            if p.requires_grad:
                assert p.grad.norm()>0
                with torch.no_grad():p.add_(p.grad,alpha=-.01)
        other=a.clone()
        other[~valid]=91.
        choice,request=net(obs)
        assert torch.equal(request,rank)and not torch.equal(choice,action)
        assert torch.equal(choice,net((other,None,valid))[0])
        assert all((not torch.equal(p,before[k]))==p.requires_grad for k,p in net.named_parameters())
    tokens=torch.eye(12).repeat(1,1,3)
    tokens[:,10]=tokens[:,1]
    val=torch.eye(12).unsqueeze(0)
    mask=torch.ones(1,12,dtype=torch.bool)
    assert retrieve(tokens,val,mask,"echo").argmax()==2
    assert retrieve(tokens,val,mask,"back").argmax()==0
    print("OVERRULE",ACTIVE,"starting parity, padding, frozen weights, gradient and direction")


if __name__=="__main__":check()
