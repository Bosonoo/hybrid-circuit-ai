"""Add a charge shared across punctuation spans to the existing selector."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seesaw_cell import Response,H,FEATURE,passage,combine,torch
from partition_cell import spans
from treble_cases import TRAIN
F=torch.nn.functional


def spread(u,index,valid):
    """Linear-time inclusive sums. Ignore padding, including an empty final span."""
    source=u.masked_fill(~valid,0.)
    acc=torch.zeros_like(source).scatter_add(1,index,source)
    count=torch.zeros_like(source).scatter_add(1,index,valid.to(u.dtype))
    return (acc/count.clamp_min(1.).sqrt()).gather(1,index).masked_fill(~valid,0.)


def teaching(drive,index,valid,role):
    """Teaching data only. Compare offsets in the two competing statements."""
    assert drive.ndim==2 and drive.shape==index.shape==valid.shape
    assert role.shape==(len(drive),)and ((role==1)|(role==2)).all()
    assert (index.max(1).values==2).all()
    def mean(select):
        use=(index==select[:,None])&valid
        assert use.any(1).all()
        return (drive*use).sum(1)/use.sum(1)
    lead=mean(role)-mean(3-role)
    return F.softplus(-lead).mean(),int((lead>0).sum())


class Reader(Response):
    def __init__(self,base,mode):
        super().__init__(True)
        assert base.centred and base.style=="close"and mode in TRAIN
        self.load_state_dict(base.state_dict(),strict=True)
        self.extra=torch.nn.Parameter(torch.zeros(H))
        self.mode=mode
        assert sum(p.numel()for p in self.parameters())==7095

    def drive(self,z,x,valid):
        raw=z@self.extra
        if self.mode!="word":
            raw=spread(raw,spans(x,valid,"within"),valid)
        return 4.*(raw*.5).tanh()

    def assist(self,obs,role):
        x,_,valid=obs
        z=self.local(x).tanh()*valid.unsqueeze(2)
        return teaching(self.drive(z,x,valid),spans(x,valid,"within"),valid,role)

    def forward(self,obs,cut=False):
        if cut:return super().forward(obs)
        x,_,valid=obs
        z=self.local(x).tanh()*valid.unsqueeze(2)
        a,b=z.chunk(2,2)
        m=passage(x,valid,self.steps,self.style)
        h=torch.cat((m@a,m.transpose(1,2)@b),2)
        rank=(self.select(z).squeeze(-1)+self.drive(z,x,valid)).masked_fill(~valid,-1.e4)
        w=rank.softmax(1).unsqueeze(-1)
        pair=combine(h,z.roll(H//2,2),w,True)
        whole=torch.cat(((w*z).sum(1),4.*pair),1)
        policy=self.intent(whole).log_softmax(-1)
        relation=(w*self.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(z).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)
