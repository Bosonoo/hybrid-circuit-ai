"""SEMAPHORE. Change the common signal in one interaction, retaining the other currents."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_cell import Task as Earlier,torch,F,train_loss,H,FEATURE,WIDTH,PARAMS
from semaphore_cases import ARMS


class Task(Earlier):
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
        pair=torch.cat((past@a,past.T@b),-1)*z.roll(H//2,2)
        current=z+2.*pair
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~active,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        # Take out activity common to this line from the contextual side.
        # Direct, local, earlier-skill and permission calculations stay intact.
        offset=z.sum(1,True)/active.sum(1,True)
        c,d=((z-offset)*active).chunk(2,-1)
        centered=z+2.*torch.cat((past@c,past.T@d),-1)*z.roll(H//2,2)
        use=self.study in ("offset","neutral")and not cut
        rank=self.select(centered if use else current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        return torch.cat((policy[:,:2],policy[:,2:]+relation),1),rank


def check():
    torch.manual_seed(6773)
    lengths=torch.tensor([3,4,5,9,10,11,12,12])
    valid=torch.arange(12)[None,:]<lengths[:,None]
    obs=(torch.randn(8,12,WIDTH),None,valid)
    parent=Earlier("bound")
    answer=parent(obs)
    for arm in ARMS:
        net=Task(arm)
        net.load_state_dict(parent.state_dict(),strict=True)
        p,r=net(obs)
        q,t=net(obs,True)
        assert all(torch.equal(a,b)for a,b in zip((q,t),answer,strict=True))
        assert p[:,:2].equal(q[:,:2])and (r.equal(t))==(arm in ("apart","twin"))
        other=obs[0].clone();other[~valid]=100.
        assert p.equal(net((other,None,valid))[0])
        y=torch.arange(8)%4
        assert torch.allclose(p.exp().sum(1),torch.ones(len(y)))
        loss,rec=train_loss(net,(obs,y,torch.where(y>=2,1,-1)))
        loss.backward()
        # A single additive bias cancels in both positional softmaxes.
        for k,v in net.named_parameters():
            assert v.grad.isfinite().all()
            if k=="select.bias":assert v.grad.abs().max()<1.e-6
            else:assert v.grad.abs().sum()>0
    print("SEMAPHORE",PARAMS,"earlier parity, gradient, no labels and per-example mask")


if __name__=="__main__":check()
