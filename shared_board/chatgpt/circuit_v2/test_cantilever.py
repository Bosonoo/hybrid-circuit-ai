"""No labels, history, credentials, source materials or device needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_fit as fit
import cantilever_material as x
import cantilever_run as run
from cantilever_fit import torch,fingerprint,ARMS


def check():
    fit.setup()
    assert all(len(x.examples(i))==128 and all(len(v)==32 for z in range(16)for v in x.pack(i,z))
               for i in (1,2,3))
    torch.manual_seed(985283)
    v=torch.arange(10)[None,:]<torch.tensor([7,5,10,3])[:,None]
    base=torch.randn(4,10,136)*v.unsqueeze(-1)
    base[:,:,36:38]=0
    base[:2,2,36]=1.
    changed=base.clone()
    changed[:,:,39]=0
    changed[:,:,40:]=x.old.cell.rms(torch.randn(4,10,96),v)
    w=x.paired((base,None,v),(changed,v))
    invalid=changed.clone()
    invalid[1,2,0]+=1
    try:x.paired((base,None,v),(invalid,v))
    except AssertionError:pass
    else:raise AssertionError("contact identity")
    assert len({fingerprint(fit.create(1,a).state_dict())for a in ARMS})==1
    for a in ARMS:
        obs=x.mapped(w,a)
        n=fit.create(1,a)
        result=n(w)
        sig=fingerprint(result)
        assert all(t.isfinite().all()for t in result)
        assert torch.equal(obs[0][:,:,:40],base[:,:,:40])
        assert torch.allclose(result[0].exp().sum(1),torch.ones(4),atol=1e-6)
        assert result[1].argmax(1).lt(v.sum(1)).all()
        assert result[2].argmax(1).lt(v.sum(1)).all()
        if a.startswith("sweep"):
            assert fingerprint(n((base,w[1].roll(1,2),v)))==sig
        else:
            other=base.clone()
            other[:,:,40:]=5000
            assert fingerprint(n((other,w[1],v)))==sig
        assert fingerprint(n((base,-w[1],v)))!=sig or a.startswith("sweep")
        m=x.cell.Response(True)if a.endswith("cov")else x.cell.Phrase("close")
        m.load_state_dict(n.state_dict())
        assert fingerprint(m(obs))==sig
        assert torch.equal(m(obs,True)[0],n(w,True)[0])
        y=torch.tensor([0,1,2,3])
        inds=torch.tensor([-1,-1,1,2])
        lesson=(w,y,inds,inds)
        commands=(tuple(t.repeat(8,*([1]*(t.ndim-1)))for t in w),torch.tensor([1,0,0,1]*8))
        batch=([lesson]*3,[torch.empty(0),commands,commands])
        stamp=fingerprint(batch)
        loss,_=fit.previous.combined(n,"balanced",batch,0)
        loss.backward()
        for layer in (n.local,n.select,n.intent,n.kind,n.at):
            assert layer.weight.grad.isfinite().all()and layer.weight.grad.abs().sum()>0
        assert fingerprint(batch)==stamp and fingerprint(n(w))==sig
    assert run.old.cell is fit.previous.base.cell
    print("CANTILEVER. Identical start, source separation, four decisions, address and gradients")


if __name__=="__main__":check()
