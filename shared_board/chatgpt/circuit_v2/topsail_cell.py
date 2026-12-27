"""TOPSAIL. Shared versus distinct signal pickup in the current owner's words."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quilt_cell import Gate as Base,torch,nn,FEATURE,enhance,PARAMETERS,WIDTH
from topsail_cases import FIT

EXTRA={k:16*2*WIDTH[k]for k in WIDTH}


class Gate(Base):
    def __init__(self,k,variant):
        super().__init__(k)
        assert variant in FIT
        self.variant=variant
        self.salience=nn.Linear(self.units,8,bias=False)
        self.use=nn.Linear(self.units,8,bias=False)
        nn.init.zeros_(self.use.weight)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]+EXTRA[k]

    def inherit(self,old):
        absent,unused=self.load_state_dict(old.state_dict(),strict=False)
        assert not unused and sorted(absent)==["salience.weight","use.weight"]
        assert not self.use.weight.any()
        return self

    def forward(self,x,valid,broadcast=False):
        assert x.shape[:2]==valid.shape and x.size(2)==FEATURE
        n,t,_=x.shape
        length=valid.sum(1)
        loc=torch.arange(t,device=x.device)
        rev=(length[:,None]-loc-1).clamp_min(0)
        def reverse(v):
            return v.gather(1,rev[:,:,None].expand(-1,-1,v.size(-1)))
        a,b=self.left(x),self.right(reverse(x))
        full=torch.cat((a,b),-1)
        last=full.gather(1,(length-1)[:,None,None].expand(n,1,self.units)).squeeze(1)
        features=torch.cat((a,reverse(b)),-1)
        units=(self.site(features)+self.bias(last)[:,None,:]).tanh()
        words=self.pointer(units).squeeze(-1).masked_fill(~valid,-1.e4)
        drives=self.command(last)
        sites=torch.cat((drives[:,8:],words),1)
        scores=enhance(sites,16.*x[:,:,-1],valid)
        local=scores.softmax(1)[:,1:]
        # Same total mass, equal compute and same local states in both arms.
        average=local.sum(1,True)*valid/length[:,None]
        selective=not broadcast and self.kind!="mean"
        weight=local if selective else average
        chosen=(weight[:,None]@features).squeeze(1)
        action=drives[:,:8]+self.detail(chosen)
        # Every decision is allowed to read the same complete owner message.
        a=self.salience(features).masked_fill(~valid.unsqueeze(-1),-1.e4).softmax(1)
        common=a.mean(-1,keepdim=True).expand_as(a)
        evidence=self.use(features)
        joint=(common*evidence).sum(1)
        distinct=(a*evidence).sum(1)
        change=joint if self.variant=="shared"else distinct
        return action+change,scores


def check():
    torch.manual_seed(77803)
    for arm in ("rc","gru"):
        base=Base(arm)
        # A live nonzero base tests that the new neutral return keeps past answers.
        with torch.no_grad():
            for p in base.parameters():p.normal_(0.,.08)
        x=torch.randn(9,16,40)
        mask=torch.arange(16)[None,:]<(torch.arange(9)+4)[:,None]
        first,site=base(x,mask)
        layer=Gate(arm,"shared").inherit(base)
        for v in FIT:
            layer.variant=v
            out,at=layer(x,mask)
            assert torch.equal(first,out)and torch.equal(site,at)
        out.square().sum().backward()
        assert layer.use.weight.grad.abs().sum()>0 and not layer.salience.weight.grad.any()
        with torch.no_grad():layer.use.weight.normal_(0.,.2)
        layer.zero_grad(set_to_none=True)
        mixed=layer(x,mask)[0]
        mixed.square().sum().backward()
        assert layer.salience.weight.grad.abs().sum()>0
        layer.variant="shared"
        pooled=layer(x,mask)[0]
        assert not torch.allclose(mixed,pooled)
        extra=x.clone()
        extra[~mask]*=-40
        for v in FIT:
            layer.variant=v
            assert torch.equal(layer(extra,mask)[0],layer(x,mask)[0])
            assert torch.equal(site,layer(x,mask)[1])
        with torch.no_grad():
            layer.salience.weight.zero_()
            a=layer(x,mask)[0]
            layer.variant="separate"
            assert torch.allclose(a,layer(x,mask)[0],atol=2.e-6)
        print("TOPSAIL",arm,EXTRA[arm],"neutral, masked, first and later gradients, shared limit passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    check()
