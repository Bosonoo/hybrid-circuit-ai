"""Arbitrary-number tests. No training material or outcome files needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import remnantr_cell as m
import seafold_wire as w
from remnantr_cell import torch,Refrain


def displacement():
    lengths=torch.arange(129)
    end=128+(lengths%2)
    a=torch.arange(129).view(1,-1)
    active=((a>=(end-lengths)[:,None])&(a<end[:,None]))[:,None,:]
    recent=m.visible(active)[:,0]
    assert torch.equal(recent.sum(1),lengths.clamp_max(32))
    data=torch.randn((129,129,192))
    shifted=m.displaced(data,active)
    assert torch.equal(data[:,:,:96],shifted[:,:,:96])
    for j,n in enumerate(lengths.tolist()):
        old=(active[j,0]&~recent[j])
        assert torch.equal(data[j,~old],shifted[j,~old])
        expected=torch.roll(data[j,old,96:],-(int(old.sum())//2),dims=0)
        assert torch.equal(shifted[j,old,96:],expected)
        assert int(old.sum())==max(n-32,0)


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    torch.manual_seed(991139)
    displacement()
    net=w.Writer(w.Longview(Refrain("large",False,1),"fade",False),"open",False)
    net.requires_grad_(False).eval()
    # Make the normally neutral coupling nonzero. Otherwise reading anything
    # would be indistinguishable from never opening the bank at all.
    for layer in (net.base.spread,net.base.intensity):
        torch.nn.init.normal_(layer.weight,std=.05)
    assert sum(v.numel()for v in net.parameters())==w.AMOUNT
    original=w.flat(net)
    a=torch.randint(8,4096,(2,168))
    a[:,0]=0
    a[:,1]=1
    a[1,32:43]=torch.tensor([3,2,64,65,3,1,244,31,3,2,27])
    a[1,45]=0
    a[1,50]=1
    a[0,-7:]=torch.tensor([3,2,301,3,1,197,3])
    def emit():
        previous=None
        out=[]
        for x in a.unbind(1):
            logit,previous=net(x[:,None],previous)
            out.append(logit)
        return torch.cat(out,1)
    base=emit()
    m.change(net,"covered")
    assert torch.equal(emit(),base)
    del net.base.read
    expanded=emit()
    assert torch.allclose(expanded[:,:34],base[:,:34],atol=2e-5,rtol=1e-5)
    assert (expanded[:,40:]-base[:,40:]).abs().max()>.001
    net.base.read=m.MethodType(m.shift,net.base)
    altered=emit()
    assert torch.equal(expanded[:,:35],altered[:,:35])
    assert (expanded[:,40:]-altered[:,40:]).abs().max()>.001
    assert original==w.flat(net)
    print("REMNANTR",w.AMOUNT,m.VALUES,"fixed parameters, identical covered trajectory and active interventions")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
