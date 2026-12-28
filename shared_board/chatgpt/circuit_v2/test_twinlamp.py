"""Check local dynamics, restart, silence and observer separation."""
from pathlib import Path
import sys,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlamp_cell import (Filter,torch,ARMS,D,expanded,weight,feedback,PARAMS)


def test():
    torch.manual_seed(46391)
    model=Filter()
    x=torch.randn(8,30,D).tanh()
    live=torch.ones_like(x[:,:,0],dtype=torch.bool)
    reset=live.clone()&False
    live[2:5,12:17]=False
    live[:,-2:]=False
    roles=live.long()*0
    roles[:7,1:4]=1
    roles[:7,6:10]=2
    x[1,:12]=x[0,:12]
    for a in ARMS:
        model.zero_grad()
        p=model.initial(8)
        z,end,g,r,d=model(x,live,reset,p,a)
        assert r[~live].eq(1).all()and g[~live].eq(0).all()
        assert torch.equal(z[0,:12],z[1,:12])
        assert torch.equal(z[2:5,11],z[2:5,16])
        assert torch.equal(z[:,-1],z[:,-3])
        if a in ("joint","route"):assert torch.equal(r[:,:,0],r[:,:,1])
        if a in ("joint","fade"):assert torch.equal(d[:,:,0],d[:,:,1])
        mem=expanded(g,r)
        w=weight(mem,d[:,-1])
        assert w.min()>=0 and w.max()<=1
        if a=="joint":
            ratio=w[:2,:12]/w[:2,:12].sum(1,keepdim=True)
            torch.testing.assert_close(ratio[0],ratio[1],rtol=1.e-5,atol=1.e-6)
        assert torch.allclose((x*w.unsqueeze(-1)).sum(1)/64,z[:,-1],atol=2.e-6)
        assert torch.equal(weight(mem.flip(-1),d[:,-1].flip(-1)),w)
        state=p
        for k in range(x.size(1)):
            tick,state,*_=model(x[:,k:k+1],live[:,k:k+1],reset[:,k:k+1],state,a)
            torch.testing.assert_close(tick[:,0],z[:,k],atol=2.e-6,rtol=1.e-5)
            if k==12:
                buf=io.BytesIO()
                torch.save(state,buf)
                buf.seek(0)
                before=state
                state=torch.load(buf,weights_only=True)
                assert all(torch.equal(u,v)for u,v in zip(before,state,strict=True))
        y=torch.randn_like(x[:,:1,:])
        new=model(y,live[:,:1],live[:,:1],state,a)
        clean=model(y,live[:,:1],reset[:,:1],p,a)
        assert torch.equal(new[0],clean[0])
        costs,weights=feedback(model,x,live,roles,a)
        changed,other=feedback(model,x,live,roles.roll(2,1),a)
        assert torch.equal(weights,w) and torch.equal(weights,other) and costs!=changed
        costs.backward()
        for layer in model.parameters():
            assert torch.isfinite(layer.grad).all() and layer.grad.abs().sum()>0
    print("TWINLAMP",PARAMS,"parameters, temporal controls, swap, reset, read, restart and gradient checks passed")


if __name__=="__main__":
    torch.set_num_threads(1)
    test()
