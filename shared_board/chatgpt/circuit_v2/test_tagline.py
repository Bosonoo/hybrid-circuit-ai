"""TAGLINE. Parity, both gradient steps and isolation of valid sites from padding."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tagline_cell import torch,threader_cell,ARMS,views,inputs,Edit,Merged,Vote
from ballotbox_cell import Receiver


def test():
    torch.set_num_threads(1)
    torch.manual_seed(514249)
    core=threader_cell.Gate("rc").eval().requires_grad_(False)
    guide=Vote("guide").eval().requires_grad_(False)
    guide.send.weight.normal_()
    initial=Receiver(core,guide)
    x=torch.randn(9,35,39)
    valid=torch.arange(35)[None,:]<torch.arange(15,24)[:,None]
    p,q=initial(x,valid)
    pack,_=views(core,x,valid)
    for a in ARMS:
        add=Edit(a)
        net=Merged(core,guide,add)
        y,h=net(x,valid)
        z=add(*inputs(x,pack,guide,a))
        assert torch.equal(y,p)and torch.equal(h,q)
        assert torch.equal(z[1],guide(*pack)[1])
        y.square().mean().backward()
        assert add.receive.weight.grad.abs().max()==0 and add.send.weight.grad.abs().sum()>0
        add.zero_grad()
        with torch.no_grad():add.send.weight.normal_(std=.2)
        w,n=net(x,valid)
        w.square().mean().backward()
        assert add.receive.weight.grad.abs().sum()>0 and torch.equal(n,q)
        alt=torch.where(valid[:,:,None],x,torch.randn_like(x)*30.)
        assert torch.equal(w,net(alt,valid)[0])
        steps=torch.randn(5,19,16)
        u=torch.zeros_like(steps[:,0])
        old=[]
        for item in steps.unbind(1):
            old.append(u)
            u=.75*u+.25*item
        assert torch.allclose(add.contact[:19,:19]@steps,torch.stack(old,1),atol=2.e-6)
    print("TAGLINE parity, activation gradients, address, padding and causal recurrence passed")


if __name__=="__main__":test()
