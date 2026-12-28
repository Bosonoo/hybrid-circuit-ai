"""Test a second sweep of the same local product. No second deposit, new tensor, or text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cell import Decide,H,FEATURE,torch,F,PARAMS


class Helm(Decide):
    def __init__(self,mix):
        super().__init__()
        self.mix=mix

    def forward(self,obs,cut=False):
        if not self.mix or cut:return super().forward(obs)
        x,_,valid=obs
        live=valid.unsqueeze(-1)
        u=self.local(x).tanh()*live
        past=self.steps[:x.size(1),:x.size(1)]

        def interact(z):
            a,b=z.chunk(2,-1)
            return torch.cat((past@a,past.T@b),-1)*z.roll(H//2,2)

        current=u+2.*interact((u+2.*interact(u)).tanh())
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~live,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        choice=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        where=self.at(current).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return choice,rank,where.masked_fill(~valid,-1.e4)


def unit():
    torch.manual_seed(29230849)
    import switchman_cell
    x=torch.randn(5,17,switchman_cell.WIDTH)
    live=torch.arange(17)[None,:]<torch.tensor([4,6,12,15,17])[:,None]
    obs=(x,None,live)
    a=Helm(False);b=Helm(True)
    b.load_state_dict(a.state_dict(),strict=True)
    assert sum(q.numel()for q in b.parameters())==PARAMS==7047
    base=a(obs)
    first=[x.detach().clone()for x in b(obs)]
    assert all(torch.equal(q,r)for q,r in zip(base,b(obs,True),strict=True))
    assert not torch.equal(base[0],first[0])
    # Only the current line can affect these currents. Nothing is handed from one call to the next.
    v=x.clone()
    v[~live]=-1.e5
    assert all(torch.equal(q,r)for q,r in zip(first,b((v,None,live)),strict=True))
    v[3:]=v[3:]*1500
    b((v,None,live))
    assert all(torch.equal(q,r)for q,r in zip(first,b(obs),strict=True))
    assert all(torch.equal(q[:3],r[:3])for q,r in zip(first,b((v,None,live)),strict=True))
    y,r,s=b(obs)
    assert (y.exp().sum(1)-1).abs().max()<1.e-6
    loss=-y[:,3].mean()+F.cross_entropy(r,torch.ones(5,dtype=torch.long))+s[:,1].mean()
    loss.backward()
    assert all(p.grad.isfinite().all()and p.grad.abs().sum()>0 for p in b.parameters())
    print("HELMSMAN paired local effects, no future leakage, gradients, parity and padding verified")


if __name__=="__main__":unit()
