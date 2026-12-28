"""Cross-check scalar evolution, blank and reset behaviour, labels and coupling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bridle_cell import Admit,torch
from buckle_cell import Pulse
import bridle_cases as a


def test():
    torch.manual_seed(7714)
    torch.set_num_threads(1)
    model=Pulse("bind")
    with torch.no_grad():model.last.weight.fill_(.3)
    x=torch.randn(4,64,128)
    live=torch.rand(4,64)>.18
    clear=torch.zeros_like(live)
    clear[:,21]=True
    for name,h in a.RATES.items():
        cell=Admit(model,name)
        before=model(x,live,None,clear)
        d,v=cell(x,live,None,clear)
        assert torch.equal(before[0],d)and torch.equal(before[1],v[:,:,:-1])
        with torch.no_grad():cell.w.weight.normal_(0.,.04)
        d,v=cell(x,live,None,clear)
        z=torch.zeros(4,1)
        for k in range(x.size(1)):
            p=cell.w(x[:,k])
            old=z.masked_fill(clear[:,k:k+1],0.)
            z=torch.where(live[:,k:k+1],h*old+p,old)
            assert torch.allclose(z,v[:,k,-1:],atol=4.e-6,rtol=0.)
        altered=x.clone()
        altered[:,36:]=x[:,36:].flip(0)
        assert torch.equal(d[:,:36],cell(altered,live,None,clear)[0][:,:36])
        assert torch.allclose(d[:,21:],cell(x[:,21:],live[:,21:],None,clear[:,21:])[0],atol=4.e-6,rtol=0.)
        assert (d.abs()<=before[0].abs()).all()
        s=x[:,:1]*0
        held=cell(s,live[:,:1]&False,v[:,-1],None)
        assert torch.equal(v[:,-1],held[1][:,-1])
        print("BRIDLE",name,"scalar, blank, reset, future, base and bound")
    a.audit()


if __name__=="__main__":test()
