"""PROMPTER. Restrict only one pairwise interaction to the indicated speech span."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cell import Decide,PARAMS,H,FEATURE,torch,F
from loom_cell import BODY,META
from switchman_cell import WIDTH
from helmsman_cell import Helm

ARMS=("close","shift","level")
MODES=("direct","original",*ARMS,"close_cut","level_cut")
assert BODY==32 and META==7 and FEATURE==40 and WIDTH==136


def passage(x,valid,steps,mode):
    # The two live currents at these offsets mark punctuation following a word.
    # The closing word is on the same side of the boundary as its introduction.
    assert mode in ARMS
    t=x.size(1)
    p=x[:,:,BODY+4:BODY+6].amax(-1)*valid
    if mode=="shift":
        count=valid.sum(1,True)
        index=(torch.arange(t,device=x.device)[None,:]+2)%count
        p=p.gather(1,index)*valid
    breaks=p.cumsum(1)-p
    permitted=(breaks[:,None,:]==breaks[:,:,None])&valid[:,None,:]&valid[:,:,None]
    weight=steps[None,:t,:t]*permitted
    if mode=="level":
        mask=weight>0
        weight=mask*(weight.sum(-1,True)/mask.sum(-1,True).clamp_min(1))
    return weight


class Phrase(Decide):
    def __init__(self,style):
        super().__init__()
        assert style in (*ARMS,"original")
        self.style=style

    def forward(self,obs,cut=False):
        if self.style=="original"or cut:return super().forward(obs)
        x,_,valid=obs
        wake=valid.unsqueeze(-1)
        z=self.local(x).tanh()*wake
        a,b=z.chunk(2,-1)
        m=passage(x,valid,self.steps,self.style)
        current=z+2.*torch.cat((m@a,m.transpose(1,2)@b),2)*z.roll(H//2,2)
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~wake,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(current).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)


def test():
    from loom_cell import Surface
    torch.manual_seed(1840385)
    torch.set_num_threads(1)
    values=('A sign says "go." I say "wait."','First word. What comes next? End!',
            'Just read this quietly.', 'Who said "no"? Answer now.')
    x=torch.randn(len(values),18,WIDTH)
    valid=torch.zeros(len(x),18,dtype=torch.bool)
    for j,line in enumerate(values):
        tokens=Surface.parse(line)
        valid[j,:len(tokens)]=True
        x[j,:len(tokens),BODY:BODY+META]=torch.tensor([z[1]for z in tokens])
    ref=Helm(False)
    a,b,d=[passage(x,valid,ref.steps,m)for m in ARMS]
    assert a[0,3,0]>0 and a[0,4,3]==0 and a[0,6,4]>0
    assert a[1,2,1]==a[1,5,4]==0
    assert torch.allclose(a.sum(-1),d.sum(-1))and not torch.equal(a,d)and not torch.equal(a,b)
    assert not torch.triu(a).count_nonzero()and not a[~valid].count_nonzero()
    assert not a.transpose(1,2)[~valid].count_nonzero()
    x2=x.clone();x2[~valid]=4.e3
    obs=x,None,valid
    check=ref(obs)
    for style in ("original",*ARMS):
        net=Phrase(style)
        net.load_state_dict(ref.state_dict(),strict=True)
        assert sum(p.numel()for p in net.parameters())==PARAMS==7047
        assert all(torch.equal(v,w)for v,w in zip(check,net(obs,True),strict=True))
        first=net(obs)
        assert all(torch.equal(v,w)for v,w in zip(first,net((x2,None,valid)),strict=True))
        assert (first[0].exp().sum(1)-1).abs().max()<1.e-6
        loss=-first[0][:,3].mean()+F.cross_entropy(first[1],torch.ones(len(x),dtype=torch.long))+first[2][:,1].mean()
        loss.backward()
        assert all(p.grad.isfinite().all()and p.grad.abs().sum()>0 for p in net.parameters())
    print("PROMPTER punctuation, displacement, matched gain, cut, padding and gradient checks")


if __name__=="__main__":test()
