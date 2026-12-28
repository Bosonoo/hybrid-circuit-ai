"""STAYSTITCH. Penalise losses of influence over the horizon, during training only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlampr_loss import lessons,averaged,torch,F,m
from twinlampr_loss import objective as original

ARMS=("stable","early","full","shared")


def deposits(logits,y,heard,which_first,pos):
    """Sum negative log holds strictly AFTER the contributing piece."""
    live=heard.unsqueeze(-1)
    span=y.ne(0)
    valid=span.long().flip(1).cumsum(1).flip(1).gt(0).unsqueeze(-1)
    activity,side=logits[:,:,:2].unbind(-1)
    send=F.softplus(-activity)
    choose=torch.stack((F.softplus(-side),F.softplus(side)),-1)
    keep=F.softplus(-logits[:,:,2:])*live

    def future(cost):
        tails=cost.flip(1).cumsum(1).flip(1)
        return torch.cat((tails[:,1:],torch.zeros_like(tails[:,:1])),1)

    end=future(keep)
    early=future(keep*valid)
    shared=end.mean(-1,keepdim=True).expand_as(end)
    target=torch.where(y.eq(1),~which_first[:,None],which_first[:,None]).long()
    losses=[]
    for t in (send.unsqueeze(-1)+choose,early,end,shared):
        val=torch.gather(t,2,target.unsqueeze(-1)).squeeze(-1)
        subtotal=0.
        for kind in (1,2):
            part=y.eq(kind)
            subtotal=subtotal+.5*averaged((part*val).sum(1)/part.sum(1).clamp_min(1),pos)
        losses.append(subtotal)
    return losses


def objective(model,x,heard,y,a,mode):
    if mode=="guide":return original(model,x,heard,y,a,mode)
    assert mode in ARMS
    sh,g,r,d=model.controls(x,heard,torch.zeros_like(heard),model.initial(len(x))[0],"split")
    w=m.weight(m.expanded(g,r),d[:,-1])
    main=m.loss(w,y,heard)+m.share(w,y,heard)
    enabled,pos,left,_=a.unbind(1)
    read=model.read(sh[:,-1]).float()
    target=torch.stack((pos&left,pos&~left),-1).float()
    gate=F.binary_cross_entropy_with_logits(read,target,reduction="none").mean(-1)
    vote=averaged(gate,enabled)
    raw=model.control(torch.cat((x,sh),-1)).float()
    store,early,end,shared=deposits(raw,y,heard,left,pos)
    term=store+{"stable":0.,"early":early,"full":end,"shared":shared}[mode]
    total=main+.5*term+.5*vote
    return total,w.detach(),dict(base=main,ordinal=store,decision=vote,early=early,end=end,
          shared=shared,active=int(pos.sum()),votes=int((read.gt(0)==target.bool()).all(1)[enabled].sum()))
