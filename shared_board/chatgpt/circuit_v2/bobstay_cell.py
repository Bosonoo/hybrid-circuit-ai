"""BOBSTAY. Record common-prefix voltages while trying an existing adjacent current."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import endcap_cell as edge
from endcap_cell import torch,nn,ARMS
from pilothouse_cell import TOTAL


class Listen(nn.Module):
    """The tape has no influence on the next state. These are the 17 logits before the first pulse."""
    def __init__(self,relay):
        super().__init__()
        assert relay.arm=="carry"
        self.edge=edge.Link(relay,"normal")
        self.arm="carry"
        self.history=[]

    def reset(self,mode):
        assert mode in ARMS
        self.edge.mode=mode
        self.history.clear()

    def forward(self,x,old):
        current,after,delta=self.edge(x,old)
        assert len(current)==1 and current.isfinite().all()
        self.history.append((x[0].tolist(),old[0].tolist(),current[0].tolist()))
        return current,after,delta


def attach(actor):
    net=actor.author.net
    assert not isinstance(net.treadle,Listen)
    n=sum(p.numel()for p in net.parameters())
    listen=Listen(net.treadle).eval()
    net["treadle"]=listen
    assert n==sum(p.numel()for p in net.parameters())
    assert not any(p.requires_grad for p in net.parameters())
    return listen


def test():
    from treadle_cell import Advance
    torch.manual_seed(628513)
    x=torch.zeros(1,52)
    old=torch.zeros(1,15)
    x[:,17+5]=1
    old[:,5]=1
    a=Advance("carry")
    v=Listen(a)
    for k in ARMS:
        v.reset(k)
        assert all(torch.equal(u,t)for u,t in zip(v(x,old),a(x,old),strict=True))
    x[:,-1]=1
    gains={}
    for k in ARMS:
        v.reset(k)
        out=v(x,old)
        gains[k]=out[0]-a(x,old)[0]
        assert torch.equal(out[1],out[0].softmax(1)[:,2:])
        assert len(v.history)==1
    f=gains["forward"]
    assert f[0,8]==24 and f.count_nonzero()==1 and torch.equal(f,2*gains["half"])
    assert not gains["reverse"].count_nonzero()and not gains["normal"].count_nonzero()
    x[0,17+15+6]=1
    v.reset("forward")
    assert not v(x,old)[0].count_nonzero()
    x.zero_()
    x[:,-1]=1
    x[:,17+4]=1
    old.zero_()
    old[:,4]=1
    assert not v(x,old)[0].count_nonzero()
    print("BOBSTAY unchanged first contact, end, channel boundary and direction checked",TOTAL)


if __name__=="__main__":test()
