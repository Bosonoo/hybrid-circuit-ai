"""Two raw features on top of the same frozen opening. One small learnable map."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from baton_cell import Focus,torch,nn,PARAMETERS as N
from loom_cell import FEATURE
from footlightsr_cases import contact
PARAMETERS={k:v+2*FEATURE for k,v in N.items()}


class Input(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        self.core=base.requires_grad_(True)
        self.adapter=nn.Linear(2,FEATURE,bias=False)
        nn.init.zeros_(self.adapter.weight)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[kind]

    def forward(self,x,valid):
        y=self.adapter(x[:,:,FEATURE:])
        return self.core(x[:,:,:FEATURE]+y,valid)


def material(surface,strings,width=None):
    x,_,valid=surface.lines(strings,width)
    edges=torch.tensor(contact(strings,x.size(1)),dtype=x.dtype)
    # Already observed initial capital and last-word currents.
    plain=x[:,:,[32,35]]
    assert plain.shape==edges.shape and not plain[~valid].any()and not edges[~valid].any()
    return x,valid,plain,edges


def check():
    torch.manual_seed(4319)
    for name in N:
        model=Input(Focus(name),name)
        x=torch.randn(3,7,FEATURE)
        mask=torch.arange(7)[None]<torch.tensor([2,5,7])[:,None]
        extra=torch.randn(3,7,2)
        y=torch.cat((x,extra),2)
        with torch.no_grad():
            model.core.pointer.weight.normal_()
            model.core.null.weight.normal_()
            assert torch.equal(model.core(x,mask),model(y,mask))
            model.adapter.weight.normal_()
            intact=model(y,mask)
            y[~mask]=100.
            assert torch.equal(intact,model(y,mask))
            assert not torch.equal(model.core(x,mask),intact)
            other=y.clone()
            other[1:]=torch.randn_like(other[1:])
            assert torch.equal(intact[0],model(other,mask)[0])
        model(y,mask).sum().backward()
        assert model.adapter.weight.grad.isfinite().all()and model.adapter.weight.grad.abs().max()>0.
        print(name,"input isolation and gradient ok")
