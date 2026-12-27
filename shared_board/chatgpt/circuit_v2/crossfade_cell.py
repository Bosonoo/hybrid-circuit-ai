"""CROSSFADE. One contact between request-wide and local evidence during selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from footlightsr_cell import Input as Prior,FEATURE,torch,nn,N,material,Focus
from threader_cell import WIDTH,F
CONTACTS=24
PARAMETERS={k:z+2*FEATURE+CONTACTS*(4*WIDTH[k]+10+FEATURE+1)for k,z in N.items()}


class Input(Prior):
    def __init__(self,base,kind,method):
        super().__init__(base,kind)
        assert method in ("sum","product")
        self.method=method
        n=2*WIDTH[kind]
        self.where=nn.Linear(n+10,CONTACTS,bias=False)
        self.global_map=nn.Linear(n+FEATURE,CONTACTS,bias=False)
        self.send=nn.Linear(CONTACTS,1,bias=False)
        nn.init.zeros_(self.send.weight)
        assert sum(w.numel()for w in self.parameters())==PARAMETERS[kind]

    def forward(self,x,valid,cut=False,donor=None):
        core=self.core
        n,t,_=x.shape
        ex=x[:,:,FEATURE:]*valid[:,:,None]
        raw=x[:,:,:FEATURE]
        value=raw+self.adapter(ex)
        length=valid.sum(1)
        rev=(length[:,None]-torch.arange(t,device=x.device)-1).clamp_min(0)
        def reverse(v):
            return v.gather(1,rev[:,:,None].expand(-1,-1,v.size(-1)))
        a,b=core.left(value),core.right(reverse(value))
        pair=torch.cat((a,b),-1)
        site=torch.cat((a,reverse(b)),-1)
        last=pair.gather(1,(length-1)[:,None,None].expand(n,1,pair.size(2))).squeeze(1)
        local=F.pad(ex,(0,0,2,2)).unfold(1,5,1).reshape(n,t,10)
        mean=(raw*valid[:,:,None]).sum(1)/length[:,None]
        spatial=self.where(torch.cat((site,local),-1))
        broad=self.global_map(torch.cat((last,mean),-1))
        if donor is not None:broad=broad[donor]
        broad=broad[:,None]
        drive=(core.site(site)+core.context(last)[:,None]).tanh()
        merge=(spatial+broad).tanh()if self.method=="sum"else spatial.tanh()*broad.tanh()
        z=core.pointer(drive)
        if not cut:z=z+self.send(merge)
        z=z.squeeze(-1).masked_fill(~valid,-1.e4)
        return torch.cat((core.null(last),z),1)


def check():
    torch.manual_seed(99813)
    for kind in N:
        x=torch.randn(4,10,FEATURE+2)
        mask=torch.arange(10)[None]<torch.tensor([2,7,4,10])[:,None]
        inputs=x[:,:,:FEATURE]
        for method in ("sum","product"):
            net=Input(Focus(kind),kind,method)
            nn.init.normal_(net.core.pointer.weight)
            nn.init.normal_(net.core.null.weight)
            reference=net.core(inputs,mask)
            assert torch.equal(reference,net(x,mask))
            nn.init.normal_(net.send.weight)
            assert torch.equal(reference,net(x,mask,cut=True))
            keep=net(x,mask)
            assert not torch.equal(keep,reference)
            assert not torch.equal(keep,net(x,mask,donor=torch.arange(4)^2))
            other=x.clone()
            other[~mask]=1000.
            assert torch.equal(keep,net(other,mask))
            nn.init.normal_(net.adapter.weight)
            z=net(x,mask)
            assert torch.equal(z,net(other,mask))
            assert torch.equal(net(x,mask,cut=True),Prior.forward(net,x,mask))
    print("CROSSFADE",PARAMETERS,"initial parity, return cut, swaps and padding pass")
