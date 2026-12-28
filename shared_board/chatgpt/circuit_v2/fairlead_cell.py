"""One cue, shared request sweeps and a bounded active address for FAIRLEAD."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotbox_cell as ballot
import archway_cell as path
import switchman_cell as parent
from switchman_cell import Task,FEATURE,H,torch,F,nn
from fairlead_cases import ARMS
from latchkey_cell import offset,resonance

PARAMS=parent.PARAMS+H+1
KEY=path.ADDR
assert PARAMS==7047 and KEY==64 and H==48


def observe(layer,seen,bank):
    words,values,valid=seen
    shared,_=ballot.views(layer.layer,words,valid)
    a=values[:,:,:KEY]/8.
    level=offset(resonance(a,bank))/16.
    return torch.cat((words,level.unsqueeze(-1),shared[0]),2),shared[1],valid


class Decide(Task):
    def __init__(self):
        super().__init__("bound")
        self.at=nn.Linear(H,1)
        nn.init.zeros_(self.at.weight)
        nn.init.zeros_(self.at.bias)
        assert sum(p.numel()for p in self.parameters())==PARAMS

    def forward(self,obs,cut=False):
        x,_,valid=obs
        live=valid.unsqueeze(-1)
        t=x.size(1)
        z=self.local(x).tanh()*live
        a,b=z.chunk(2,-1)
        past=self.steps[:t,:t]
        pair=torch.cat((past@a,past.T@b),-1)*z.roll(H//2,2)
        current=z+(0. if cut else 2.)*pair
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~live,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        where=self.at(current).squeeze(-1)+16.*x[:,:,FEATURE-1]
        site=where.masked_fill(~valid,-1.e4)
        return action,rank,site


def lesson(net,batch):
    obs,goal,mark,key=batch
    action,rank,site=net(obs)
    pos=goal>=2
    assert torch.equal(pos,mark>=0)and torch.equal(pos,key>=0)
    route=F.nll_loss(action,goal)
    select=F.cross_entropy(rank,mark,ignore_index=-1)
    locate=F.cross_entropy(site,key,ignore_index=-1)
    loss=route+.5*(select+locate)
    return loss,dict(n=len(goal),yes=int((action.argmax(1)==goal).sum()),live=int(pos.sum()),
              marker=int((rank.argmax(1)==mark).sum()),subject=int((site.argmax(1)==key).sum()),
              pieces=int(obs[2].sum()),objective=round(float(loss.detach())*1.e6),
              command=round(float(route.detach())*1.e6),locate=round(float(locate.detach())*1.e6))


def access(quality,bank,start):
    tape=path.chain(bank,start)
    score=quality(path.features(tape))
    assert score.isfinite().all()and tape.isfinite().all()and score.shape==tape.shape[:2]
    return tape,score


def retrieve(chooser,quality,obs,bank,seen,cut=False):
    action,rank,site=chooser(obs,cut)
    address=path.address(seen[1][:,:,:KEY]/8.,site)
    tape,score=access(quality,bank,address)
    hops,spent=path.limits(action,tape,score,"learn")
    response=path.select(tape,hops)
    assert torch.isfinite(response).all()and address.norm(dim=1).max()<=1.00001
    return action,rank,site,address,tape,score,hops,spent,response


def unit():
    torch.manual_seed(29121857)
    valid=torch.arange(22)[None,:]<torch.tensor([1,9,22,6,14])[:,None]
    obs=(torch.randn(5,22,parent.WIDTH),None,valid)
    # Set the novel bounded contact to the physical range.
    obs[0][:,:,FEATURE-1].sigmoid_()
    net=Decide()
    for cut in (True,False):
        y,z,k=net(obs,cut)
        original=Task.forward(net,obs,cut)
        assert torch.equal(y,original[0])and torch.equal(z,original[1])
        assert not k.softmax(1)[~valid].count_nonzero()
        u=obs[0].clone()
        u[~valid]=1024.
        assert all(torch.equal(a,b)for a,b in zip((y,z,k),net((u,None,valid),cut),strict=True))
    loss,row=lesson(net,(obs,torch.tensor([0,1,2,3,2]),torch.tensor([-1,-1,2,1,3]),torch.tensor([-1,-1,8,3,4])))
    loss.backward()
    assert all(p.grad.isfinite().all()and p.grad.abs().sum()>0 for p in net.parameters())
    print("FAIRLEAD parameters",PARAMS,"Bound parity, padding, gradients verified",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    unit()
