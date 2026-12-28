"""OVERRULER. Learn how much a repeated word should change the decision to reply."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_cell import Task as Earlier,torch,F,train_loss,H,FEATURE,WIDTH,PARAMS
from overrule_cell import retrieve as previous
ARMS=("echo","depth","centre","both")
ALL=("register","bound","twin",*ARMS)
EXPAND=("depth","both")
from torch import nn
def active(a):return 291+144+131*int(a in EXPAND)


def retrieve(x,current,valid,arm):
    base=previous(x,current,valid,"echo")
    words=F.normalize(x[:,:,:32],dim=2,eps=1.e-5)*valid[:,:,None]
    site=torch.arange(x.size(1),device=x.device)
    dt=site[None,:]-site[:,None]
    age=(valid.sum(1)[:,None]-1-site).clamp_min(0)
    match=(words@words.transpose(1,2)).clamp(0.,1.).pow(8)
    recency=valid*.1**age
    earlier=(dt>0)*valid[:,:,None]*recency[:,None,:]
    signal=(earlier*match).sum(2)
    mass=signal.sum(1,True)
    weights=signal/mass.clamp_min(1.e-4)
    ordinary=earlier.sum(2)
    ordinary=ordinary/ordinary.sum(1,True).clamp_min(1.)
    three=((dt>0)&(dt<=3)).float()/3.
    responses=three@current
    delta=((weights-ordinary)[:,None,:]@responses).squeeze(1)
    centre=delta*mass.clamp_max(1.)/delta.square().mean(1,True).sqrt().clamp_min(.25)
    return centre if arm in ("centre","both")else base


class Task(Earlier):
    def __init__(self,arm):
        super().__init__("bound")
        assert arm in ARMS
        self.study=arm
        self.gain=nn.Linear(H,3,bias=False)
        nn.init.zeros_(self.gain.weight)
        self.requires_grad_(False)
        for module in (self.intent,self.gain):module.requires_grad_(True)
        if arm in EXPAND:
            self.select.requires_grad_(True);self.kind.requires_grad_(True)
        assert sum(p.numel()for p in self.parameters()if p.requires_grad)==active(arm)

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
                # Adding a scalar to every valid position cancels in softmax.
                if k=="select.bias":assert p.grad.abs().max()<1.e-6
                else:assert p.grad.norm()>0
                with torch.no_grad():p.add_(p.grad,alpha=-.01)
        other=a.clone()
        other[~valid]=91.
        choice,request=net(obs)
        assert (torch.equal(request,rank)==(arm not in EXPAND))and not torch.equal(choice,action)
        assert torch.equal(choice,net((other,None,valid))[0])
        for k,p in net.named_parameters():
            if not p.requires_grad:assert torch.equal(p,before[k]),k
            elif k!="select.bias":assert not torch.equal(p,before[k]),k
    tokens=torch.eye(12).repeat(1,1,3)
    tokens[:,10]=tokens[:,1]
    val=torch.eye(12).unsqueeze(0)
    mask=torch.ones(1,12,dtype=torch.bool)
    assert retrieve(tokens,val,mask,"echo").argmax()==2
    assert retrieve(tokens,val,mask,"both")[0,2]>0
    assert not retrieve(torch.eye(12)[None],val,mask,"both").any()
    print("OVERRULER",tuple(map(active,ARMS)),"starting parity, padding, frozen weights, gradient and direction")


if __name__=="__main__":check()
