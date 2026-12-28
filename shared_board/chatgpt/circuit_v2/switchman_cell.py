"""SWITCHMAN. One instruction over the actual owner's line, with a conditional current for depth."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from archway_cell import nn,torch,F,FEATURE,m
from switchman_cases import ARMS

H=48
WIDTH=FEATURE+96
PARAMS=(WIDTH+1)*H+(H+1)+(FEATURE+1)*2+(H*2+1)*3


class Task(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.local=nn.Linear(WIDTH,H)
        self.select=nn.Linear(H,1)
        self.kind=nn.Linear(FEATURE,2)
        self.intent=nn.Linear(2*H,3)
        q=torch.arange(52)
        lag=q[:,None]-q[None,:]
        self.register_buffer("steps",(lag>0)*(.25*.75**(lag-1).clamp_min(0)),persistent=False)
        assert sum(p.numel()for p in self.parameters())==PARAMS

    def forward(self,obs,cut=False):
        x,_,valid=obs
        active=valid.unsqueeze(-1)
        t=x.size(1)
        z=self.local(x).tanh()*active
        a,b=z.chunk(2,-1)
        past=self.steps[:t,:t]
        pair=torch.cat((past@a,past.T@b),-1)*z.roll(H//2,2)
        current=z+(2. if self.arm in ("mix","bound")and not cut else 0.)*pair
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~active,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        result=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        return result,rank


def train_loss(model,batch,measure=False):
    x,y,where=batch
    action,rank=model(x)
    target=where>=0
    assert (y>=2).equal(target)
    loss=F.nll_loss(action,y)
    local=F.cross_entropy(rank,where,ignore_index=-1)
    objective=loss+(.5 if model.arm in ("mark","bound")else 0.)*local
    right=(action.argmax(1)==y)
    attention=(rank.argmax(1)==where)
    return objective,dict(total=len(y),active=int(target.sum()),sites=int(attention.sum()),yes=int(right.sum()),
                          lesson=int((right&target).sum()),quiet=int((right&(y==1)).sum()),prior=int((right&(y==0)).sum()),
                          cost=round(1.e6*float(loss.detach())),attention=round(1.e6*float(local.detach())))


def check():
    torch.manual_seed(81927)
    valid=torch.arange(16)[None,:]<torch.tensor([3,13,1,4,7,8,5,9])[:,None]
    obs=(torch.randn(8,16,WIDTH),None,valid)
    control=Task("plain")
    for a in ARMS:
        net=Task(a)
        net.load_state_dict(control.state_dict())
        pred,rank=net(obs)
        assert torch.allclose(pred.exp().sum(-1),torch.ones(8))
        assert not rank.softmax(1)[~valid].count_nonzero()
        assert torch.equal(net(obs,True)[0],control(obs)[0])
        other=obs[0].clone()
        other[~valid]=-29
        assert torch.equal(pred,net((other,None,valid))[0])
        if a in ("mix","bound"):assert (pred!=net(obs,True)[0]).any()
        y=torch.arange(8)%4
        obj,_=train_loss(net,(obs,y,torch.where(y>=2,0,-1)))
        obj.backward()
        for p in net.parameters():assert p.grad.isfinite().all() and p.grad.abs().sum()>0
    print(PARAMS,"parameters, no question label in forward, padding and trace controls passed")


if __name__=="__main__":check()
