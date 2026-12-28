"""FULLSPAN. Teach the same decision on earlier passages, with tags only at practice."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from staystitch_loss import lessons,averaged,torch,F,m,deposits
ARMS=("store","choose","together")


def earlier(raw,read,y,heard,enabled):
    early=~enabled
    keep=y.eq(1)
    other=y.eq(2)
    has=keep.any(1)
    left=(~other.any(1))|(keep.long().argmax(1)<other.long().argmax(1))
    target=torch.stack((has&left,has&~left),-1).float()
    choice=averaged(F.binary_cross_entropy_with_logits(read,target,reduction="none").mean(-1),early)
    select=(early&has)
    # Sum two costs on each active piece, with half weight per span if both exist.
    # As in STAYSTITCH, all holds AFTER a chosen contact must preserve it.
    send,side=raw[:,:,:2].unbind(-1)
    hold=F.softplus(-raw[:,:,2:])*heard.unsqueeze(-1)
    tails=hold.flip(1).cumsum(1).flip(1)
    later=torch.cat((tails[:,1:],torch.zeros_like(tails[:,:1])),1)
    cost=F.softplus(-send).unsqueeze(-1)+torch.stack((F.softplus(-side),F.softplus(side)),-1)+later
    which=torch.where(keep,~left[:,None],left[:,None]).long()
    charge=torch.gather(cost,2,which.unsqueeze(-1)).squeeze(-1)
    positive=(charge*keep).sum(1)/keep.sum(1).clamp_min(1)
    negative=(charge*other).sum(1)/other.sum(1).clamp_min(1)
    store=averaged((positive+negative)/(1.+other.any(1).float()),select)
    return store,choice,int(select.sum()),int(early.sum())


def objective(model,x,heard,y,a,mode):
    assert mode in (*ARMS,'full')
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
    put,select,teach,count=earlier(raw,read,y,heard,enabled)
    total=main+.5*(store+end)+.5*vote
    if mode in ("store","together"):total=total+.5*put
    if mode in ("choose","together"):total=total+.5*select
    return total,w.detach(),dict(base=main,ordinal=store,decision=vote,end=end,earlier=put,
           choice=select,positive=teach,count=count,active=int(pos.sum()),
           votes=int((read.gt(0)==target.bool()).all(1)[enabled].sum()))
