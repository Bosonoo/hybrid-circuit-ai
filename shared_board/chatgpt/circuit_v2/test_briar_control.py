"""Offline BRIAR guards. Use the pinned environment with CPU torch and tokenizers."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_core as k
from briar_core import d,c,torch
from torch import nn


class Accumulator(nn.Module):
    """Tiny differentiability fixture. Never used for scoring."""
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(29,7)

    def initial(self,n):
        return ((self.embedding.weight.new_zeros(n,7),),)

    def forward(self,x,previous,current=None):
        h=previous[0][0]
        values=self.embedding(x)
        if current is not None:values=values+current
        states=[]
        for j in range(x.shape[1]):
            h=h*.995*x[:,j:j+1].ne(0)+values[:,j]
            states.append(h)
        return torch.stack(states,dim=1)@self.embedding.weight.T,((h,),)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(2102)
    assert c.audit()==d.EXAM
    assert k.fade(50)==k.RATE and k.fade(k.N)==k.RATE*.1
    net=Accumulator()
    x=torch.randint(8,29,(4,1024))
    x[:,0]=0
    x[:,1]=1
    x[:,100]=2
    y=x.roll(-1,1)
    y[:,-1]=-100
    y[:,0:130]=-100
    e=torch.zeros_like(x)
    e[:2,341:367]=1
    z=k.temporal_check(net,x,y,e)
    assert z["whole"]["request"]>0 and z["whole"]["count"]>0
    costs,states,gradients={}, {}, {}
    for arm in k.ARMS:
        co=k.weights(y,e,arm)
        assert (co[y<0]==0).all()
        assert torch.allclose(co.sum(1),co.new_tensor([.25]*4))
        factor=float(co[0,345]/co[0,340])
        assert abs(factor-(4 if arm=="emphasis" else 1))<1e-6
        net.zero_grad()
        loss,_,tail=k.run(net,x,y,e,arm)
        loss.backward()
        costs[arm]=float(loss.detach())
        gradients[arm]=net.embedding.weight.grad.clone()
        states[arm]=k.tape(tail)
    assert len(set(states.values()))==1
    assert costs["short"]==costs["whole"]!=costs["emphasis"]
    assert not torch.equal(gradients["whole"],gradients["short"])
    assert not torch.equal(gradients["whole"],gradients["emphasis"])
    print("BRIAR fixture verified",len(states),"arms, exact truncation, reset, forward and opposite derivative checks")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
