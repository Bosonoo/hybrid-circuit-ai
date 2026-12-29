"""Checks for parity, clock composition, gradients and non-monotone transmission."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import windrose_cell as c
from windrose_cell import torch,base,ARMS


def close(a,b):
    assert a.shape==b.shape and a.isfinite().all()and b.isfinite().all()
    x=(a-b).abs().max().item()
    assert x<(1e-8 if a.dtype==torch.float64 else 2e-4),x
    return x


def naive_time(h,seconds,b):
    a=c.angle(b)*seconds
    return c.B**seconds*(a.cos()*h+a.sin()*c.rotate(h))


def trials(dtype):
    torch.manual_seed(17921)
    d=torch.randn(1,24,dtype=dtype)
    b=d[0,0]
    close(naive_time(d,4.,b),naive_time(naive_time(d,1.25,b),2.75,b))
    z=torch.linspace(-100,100,301,dtype=dtype)
    for mode in ("positive","signed"):
        r=c.scalar(mode,z)
        assert r.max()<=.950001 and r.min()>=-.950001
        if mode=="signed":assert r.min()<0
        else:assert r.min()>=-1e-6
        origin=torch.zeros(1,dtype=dtype,requires_grad=True)
        slope=torch.autograd.grad(c.scalar(mode,origin).sum(),origin)[0]
        close(slope,slope.new_full((1,),.75*c.S))
    # Negative transmission across an intermediate word must reverse an old drive.
    a=torch.zeros(1,5,2,dtype=dtype)
    a[0,0,0]=1.
    m=base.Phrase("close").steps[None,:5,:5].to(dtype)
    gain=a.new_full((1,5),-.75)
    q=c.transport(a,m,gain)
    close(q,c.serial(a,m,gain))
    assert q[0,1,0]==.25 and q[0,2,0]==-.1875 and q[0,4,0]<0
    peak=0.
    for mode in ARMS:
        n=c.create(1,mode).to(dtype)
        basic=base.create(1,"middlecov").to(dtype)
        for width in (1,6,31,52):
            x=torch.randn(8,width,136,dtype=dtype)
            x[:,:,36:38]=0
            x[::2,3::7,36]=1
            valid=torch.arange(width)[None,:]<(torch.arange(8)+width-4)[:,None].clamp(1,width)
            obs=x,None,valid
            for u,v in zip(n(obs),basic(obs),strict=True):
                assert torch.equal(u,v),(mode,width,close(u,v))
        with torch.no_grad():
            n.bias.copy_(torch.tensor([-.4,.3]))
            if n.weight is not None:n.weight.normal_(0.,.75)
        for pause in (None,torch.rand_like(valid,dtype=dtype)*2):
            x.requires_grad_(True)
            z=n.local(x).tanh()*valid[:,:,None]
            fast=n.sweep(x,valid,z,pause)
            slow=n.sweep(x,valid,z,pause,True)
            peak=max(peak,close(fast,slow))
            assert fast.abs().max()<5.001
            u=torch.randn_like(fast)/8
            active=[x,n.local.weight,n.bias]
            if n.weight is not None:active.append(n.weight)
            def gradients(y):return torch.autograd.grad(y,active,u,retain_graph=True)
            for p,q in zip(gradients(fast),gradients(slow),strict=True):
                peak=max(peak,close(p,q))
                assert p.abs().max()>0
            assert close(n(obs,pause=pause)[0],n(obs,pause=pause,slow=True)[0])<2e-4
            if mode in ("clock","turn"):
                v=torch.randn(3,5,24,dtype=dtype)
                w=n.weight[:1]if mode=="turn"else None
                r,a=c.rate(mode,v,w,n.bias[0])
                longer,phase=c.rate(mode,v,w,n.bias[0],v.new_full((3,5),3.))
                close(phase,a+3*c.angle(n.bias[0]))
                close(longer,r*.75**3)
        print(mode,dtype,round(peak,11),flush=True)
    return peak


def run():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for dtype in (torch.float64,torch.float32):trials(dtype)


if __name__=="__main__":run()
