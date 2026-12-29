"""Temporary projections through the unmodified TREBLE Source reader."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from treble_cell import Reader,spans,combine,H,FEATURE,passage,torch,F
from carillon_cases import TRAIN


def views(model,signals):
    """Same evidence, three attention normalisers. First is the entire instruction."""
    assert model.mode=="source"
    x,_,valid=signals
    z=model.local(x).tanh()*valid.unsqueeze(2)
    a,b=z.chunk(2,2)
    m=passage(x,valid,model.steps,model.style)
    h=torch.cat((m@a,m.transpose(1,2)@b),2)
    index=spans(x,valid,"within")
    assert index.max(1).values.eq(2).all()
    rank=model.select(z).squeeze(-1)+model.drive(z,x,valid)
    local=[]
    for keep in (valid,valid&(index==1),valid&(index==2)):
        assert keep.any(1).all()
        w=rank.masked_fill(~keep,-1.e4).softmax(1).unsqueeze(-1)
        pair=combine(h,z.roll(H//2,2),w,True)
        signal=torch.cat(((w*z).sum(1),4.*pair),1)
        policy=model.intent(signal).log_softmax(-1)
        relation=(w*model.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
        local.append(torch.cat((policy[:,:2],policy[:,2:]+relation),1))
    return torch.stack(local,1)


def lesson(scores,where,targets,mode):
    """32 decisions per minibatch in all three additional training conditions."""
    assert mode in TRAIN and scores.shape==(16,3,4)
    assert where.shape==(16,)and where.min()==1 and where.max()==2
    assert targets.shape==(16,2)and targets.min()==0 and targets.max()==1
    indices=torch.arange(len(where))
    current=targets[indices,where-1]
    assert torch.equal(current,indices%2)
    predicted=scores.argmax(2)
    stats=dict(joined=int((predicted[:,0]==current).sum()),
               private_lead=int((predicted[indices,where]==current).sum()),
               private_other=int((predicted[indices,3-where]==targets[indices,2-where]).sum()))
    if mode=="both":
        read=scores[:,1:]
        goal=targets
    else:
        first=scores[:,0]if mode=="double"else scores[indices,where]
        read=first[:,None].expand(-1,2,-1)
        goal=current[:,None].expand(-1,2)
    assert goal.sum()==16 and goal.numel()==32
    loss=F.nll_loss(read.reshape(-1,4),goal.reshape(-1))
    return loss,stats
