"""Synthetic electrical, causal, reversal, leakage and replay tests for SPOTLIGHT."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spotlight_cell import D,H,MODES,Filter,torch,expanded,feedback,loss,inspect,PARAMS,DEFAULT


def test():
    torch.manual_seed(9621)
    model=Filter()
    assert PARAMS==8578
    x=torch.randn(7,37,D).tanh()
    live=torch.ones_like(x[:,:,0],dtype=torch.bool)
    live[2:,28:]=False
    labels=torch.zeros_like(live,dtype=torch.long)
    labels[:6,7:14]=1
    labels[0,28:]=2
    reset=torch.zeros_like(live)
    for mode in MODES:
        z=model.initial(7)
        m,end,g,r=model(x,live,reset,z,mode)
        w=expanded(g,r)
        assert (w>=0).all()and (w<=1).all()and not w[~live].any()
        measured=(w.unsqueeze(-1)*x).sum(1)/64
        assert (measured-end[-1]).abs().max()<3.e-7
        h=z
        for k in range(x.size(1)):
            s=slice(k,k+1)
            _,h,*_=model(x[:,s],live[:,s],reset[:,s],h,mode)
            assert (h[-1]-m[:,k]).abs().max()<3.e-7
        assert (end[0]-h[0]).abs().max()<2.e-6
        assert not (model(x,live,reset,z,mode)[0]-m).any()
        # No teacher input and no future perturbation at earlier ticks.
        other=x.clone()
        other[:,15:]*=-1
        assert torch.equal(model(other,live,reset,z,mode)[0][:,:15],m[:,:15])
        off=live[:,:1]&False
        for held in (False,True):
            state=model(x[:,:1],off,~off if held else off,end,mode)[1]
            assert all(torch.equal(a,b)for a,b in zip(state,z if held else end))
        if mode=="uniform":
            assert torch.equal(w[:2,:].amin(0),w[0])
            assert torch.allclose(w[0],DEFAULT**torch.arange(36,-1,-1))
        if mode in ("write","both"):
            cost,s=feedback(model,x,live,labels,mode)
            rival,t=feedback(model,x,live,labels.roll(7,1),mode)
            assert torch.equal(s,t)and not torch.equal(cost,rival)
            cost.backward()
            for p in model.parameters():assert p.grad.isfinite().all()and p.grad.abs().sum()>0
            assert model.control.weight.grad.norm(dim=1).min()>0
            model.zero_grad(set_to_none=True)
    # A perfectly gated first clause can be cleared separately from writing a later one.
    g=torch.tensor([[0.,1.,0.,1.],[0.,1.,0.,0.]])
    r=torch.tensor([[1.,1.,0.,1.],[1.,1.,1.,1.]])
    expected=torch.tensor([[0.,0.,0.,1.],[0.,1.,0.,0.]])
    assert torch.equal(expanded(g,r),expected)
    print("SPOTLIGHT",PARAMS,"coefficients, coupled vs serial, held, reset, teacher separation, gradients and exact intervention checked")


if __name__=="__main__":
    torch.set_num_threads(1)
    test()
