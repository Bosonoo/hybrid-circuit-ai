"""COXSWAIN. Only training depends on the role annotations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coxswain_fit import (torch,fresh,cell,Decide,combined,targets,task,pin,EXTRA,ARMS,PARAMS,ADDED)


def check():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(92603085)
    assert task.shield()==EXTRA
    valid=torch.arange(14)[None,:]<torch.tensor([7,10,12,14])[:,None]
    obs=(torch.randn(4,14,136),torch.randn(4,96),valid)
    obs[0][:,:,cell.FEATURE-1].sigmoid_()
    batch=(obs,torch.tensor([0,1,2,3]),torch.tensor([-1,-1,4,5]),torch.tensor([-1,-1,7,11]))
    x=[("",int(y),0,([0,1,2]*5)[:int(n)],([0,1,2]*5)[:int(n)][::-1])
        for y,n in zip(batch[1],valid.sum(1),strict=True)]
    u,v=targets(x,valid)
    packet=(batch,batch,batch,u,v)
    model=fresh()
    assert sum(z.numel()for z in model.parameters())==PARAMS+ADDED
    # Identical policy values, no role annotation in the forward request.
    ref=model.main(obs)
    for a in ARMS:
        loss,details=combined(model,a,packet,1)
        loss.backward()
        assert model.read.weight.grad.isfinite().all()
        assert bool(model.read.weight.grad.abs().sum())==(a!="direct")
        assert not model.main.select._forward_pre_hooks
        model.zero_grad(set_to_none=True)
        assert all(torch.equal(x,y)for x,y in zip(ref,model.main(obs),strict=True))
    loss,_=combined(model,"scope",packet,0)
    loss.backward()
    torch.optim.SGD(model.parameters(),lr=.1).step()
    def gradient(a):
        model.zero_grad(set_to_none=True)
        combined(model,a,packet,1)[0].backward()
        return model.main.local.weight.grad.clone()
    assert not torch.equal(gradient("direct"),gradient("scope"))
    assert not torch.equal(gradient("shuffle"),gradient("scope"))
    net=Decide()
    net.load_state_dict(model.main.state_dict())
    assert all(torch.equal(x,y)for x,y in zip(net(obs),model.main(obs),strict=True))
    assert not any(v.startswith("read.")for v in net.state_dict())
    print("COXSWAIN",PARAMS,ADDED,"shared scores, training gradients, removal, padding and labels passed")


if __name__=="__main__":check()
