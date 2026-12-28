"""FARSHORE. Same contacts. Limit the extra context within sentences or teach rejected alternatives."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_cell import Task as Start,torch,F,H,FEATURE,WIDTH,PARAMS
from farshore_cases import ARMS


class Task(Start):
    def __init__(self,arm):
        super().__init__("bound")
        assert arm in ARMS
        self.study=arm

    def forward(self,obs,cut=False):
        x,_,valid=obs
        active=valid.unsqueeze(-1)
        t=x.size(1)
        z=self.local(x).tanh()*active
        a,b=z.chunk(2,-1)
        past=self.steps[:t,:t]
        if self.study in ("fence","both","walled")and not cut:
            # Surface already exposes this punctuation contact. The inherited
            # upstream sweeps and the decision still see the entire message.
            start=x[:,:,34].cumsum(1)
            same=start[:,:,None]==start[:,None,:]
            past=past[None]*same
        pair=torch.cat((past@a,past.transpose(-1,-2)@b),-1)*z.roll(H//2,2)
        current=z+(2. if self.arm in ("mix","bound")and not cut else 0.)*pair
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~active,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        result=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        return result,rank


def train_loss(model,batch,measure=False):
    x,y,where,marks=batch
    action,rank=model(x)
    target=where>=0
    assert (y>=2).equal(target)
    loss=F.nll_loss(action,y)
    local=F.cross_entropy(rank,where,ignore_index=-1)
    objective=loss+(.5 if model.arm in ("mark","bound")else 0.)*local
    if model.study!="fence":
        negative=marks[:,int(model.study in ("other","walled"))]
        keep=negative>=0
        assert not (keep&~target).any()
        selected=rank.gather(1,negative.clamp_min(0)[:,None]).squeeze(1)
        # Contrast the declined word against the live line's typical voltage.
        center=rank.masked_fill(~x[2],0.).sum(1)/x[2].sum(1)
        aux=F.softplus(selected-center)
        objective=objective+.5*aux.masked_fill(~keep,0.).sum()/keep.sum().clamp_min(1)
    right=(action.argmax(1)==y)
    attention=(rank.argmax(1)==where)
    return objective,dict(total=len(y),active=int(target.sum()),sites=int(attention.sum()),yes=int(right.sum()),
                          lesson=int((right&target).sum()),quiet=int((right&(y==1)).sum()),prior=int((right&(y==0)).sum()),
                          cost=round(1.e6*float(loss.detach())),attention=round(1.e6*float(local.detach())))


def check():
    torch.manual_seed(22713)
    valid=torch.arange(16)[None,:]<torch.tensor([4,11,7,14,7,8,5,9])[:,None]
    obs=(torch.randn(8,16,WIDTH),None,valid)
    x=obs[0]
    x[:,:,34]=0.
    x[:,0,34]=1.
    origin=Start("bound")
    y=torch.arange(8)%4
    marked=torch.tensor([[1,2]]*8).masked_fill((y<2)[:,None],-1)
    for arm in ARMS:
        model=Task(arm)
        model.load_state_dict(origin.state_dict())
        assert torch.equal(model(obs)[0],origin(obs)[0])
        x[:,3,34]=1.
        p,r=model(obs)
        assert (not torch.equal(p,origin(obs)[0]))==(arm in ("fence","both","walled"))
        edited=x.clone()
        edited[~valid]=13.
        assert torch.equal(p,model((edited,None,valid))[0])
        assert torch.allclose(p.exp().sum(1),torch.ones(len(p)))
        loss,record=train_loss(model,(obs,y,torch.where(y>=2,0,-1),marked))
        loss.backward()
        assert all(t.grad.isfinite().all()and t.grad.abs().sum()>0 for t in model.parameters())
        empty=train_loss(model,(obs,y,torch.where(y>=2,0,-1),torch.full_like(marked,-1)))[0]
        assert empty.isfinite()and (loss>empty).item()==(arm!="fence")
        assert torch.equal(p,model(obs)[0])
        x[:,3,34]=0.
    print(PARAMS,"matched, no-label prediction, control and masking checks passed")


if __name__=="__main__":check()
