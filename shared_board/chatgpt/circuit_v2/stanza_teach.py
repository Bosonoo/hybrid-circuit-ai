"""STANZA. Extra loss confined to the marked words in the TAGLINE practice records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tagline_teach import c,torch,F,guide,schedule,pin,fingerprint,measure,PINS,packets


def update(net,opt,block,j,arm):
    *v,y,labels,past=block
    opt.zero_grad(set_to_none=True)
    active=y.ge(0)
    logits,mass,_,here=net(*v,sites=True)
    if j==1:assert torch.equal(logits,past)
    w=F.pad(1./y[active].bincount().float(),(0,2))
    action=F.cross_entropy(logits[active],y[active],weight=w)
    retain=(logits[~active]-past[~active]).square().mean()
    def follow(group):
        attention=mass[group]
        inside=attention.masked_fill(~labels[group],-1.e4)
        return (attention.logsumexp(1)-inside.logsumexp(1)).mean()
    taught=labels.any(1)
    new=torch.arange(len(y))%30>=22
    contact=follow(taught&~new)
    extra=follow(taught&new)
    cost=action+.1*retain+.25*contact+.25*extra
    local=cost.new_zeros(())
    if arm in ("practice","combined"):
        target=labels.float()/labels.sum(1,True).clamp_min(1)
        vote=v[-1]+(target[:,None]@here).squeeze(1)
        local=F.cross_entropy(vote[taught],y[taught])
        cost=cost+.5*local
    assert cost.isfinite()
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if j==1:
        assert net.receive.weight.grad.abs().sum()==0 and net.send.weight.grad.abs().sum()>0
    if j==2:assert all(p.grad is not None and bool(p.grad.abs().sum())for p in net.parameters())
    opt.step()
    return dict(j=j,cost=float(cost.detach()),norm=float(norm),
          practice=float(local.detach()),pieces=[float(x.detach())for x in (action,retain,contact,extra)],
          right=int(logits[active].argmax(1).eq(y[active]).sum()),
          prior=int(logits[~active].argmax(1).eq(past[~active].argmax(1)).sum()))
