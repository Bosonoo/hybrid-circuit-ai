"""MULLING. Numerical and state isolation checks on small native RC layers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mulling_cell import charge,norm,torch
from book_cell import Contacts


@torch.no_grad()
def run():
    torch.manual_seed(1729)
    layer=Contacts(64,12,False)
    for scale in (1.,100.,.01):
        x=torch.randn(8,1,64)*scale
        z=torch.rand(8,64)*2.-1.
        lag=torch.randn_like(z)
        layer.leak[:2]=torch.tensor([-100.,100.])
        mask=torch.zeros(8,1,1,dtype=torch.bool)
        evidence=(x.clone(),z.clone(),lag.clone())
        v=layer(x,(z,lag),mask)
        inp=norm(x)
        drive=layer.drive(inp+layer.lag.sigmoid()*(lag[:,None]-inp))
        k,d,r=drive.chunk(3,-1)
        a=(k+layer.leak).sigmoid()
        assert a.min()==0 and a.max()==1
        t=d.tanh()
        y,(base,delay)=charge(layer,x,z,drive,v,(mask,)*4)
        assert torch.equal(y,v[0])and torch.equal(base,v[1][0])and torch.equal(delay,v[1][1])
        bits=torch.arange(8).reshape(8,1,1)
        y,(out,past)=charge(layer,x,z,drive,v,tuple(bits==i for i in range(4)))
        assert y.isfinite().all()and torch.equal(past,delay)and out.abs().max()<=1.000001
        for j,n in enumerate((2,4,8,.5,1,1,1,1)):
            hold=a[j,0].double().pow(n)
            exact=hold*z[j]+(1.-hold)*t[j,0]
            torch.testing.assert_close(out[j],exact.float(),atol=1.e-6,rtol=0.)
        assert all(torch.equal(u,v)for u,v in zip(evidence,(x,z,lag),strict=True))
        assert (out!=base).any() and torch.equal(y[4:],v[0][4:])
    print("MULLING pulse and bounds verified at 0, 1 and intermediate retention")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    run()
