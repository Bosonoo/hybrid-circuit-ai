"""PITLIGHT. A conditional answer split on the original three command contacts."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_fit as parent
from duologue_fit import torch,cell,F

TRAIN=("split","practice","together")
FROZEN=("equal","fixed","constant")
ALL=(*FROZEN,*TRAIN)
LOG2=math.log(2.)


def adjustment(logits):
    left,_,right=logits.unbind(-1)
    d=.5*(left-right)
    return (torch.logaddexp(d,-d)-LOG2).clamp_min(0)


def present(logits,mode,mean=0.):
    if mode in ("equal","practice"):return logits
    assert mode in ALL and logits.shape[-1]==3
    a,q,r=logits.unbind(-1)
    add=mean if mode=="constant"else adjustment(logits)
    return torch.stack((a,q+add,r),-1)


def create(i,mode,mean=0.,initial=None):
    assert mode in ALL and math.isfinite(mean)and mean>=0
    net=cell.create(i,"middlecov")
    if initial is not None:net.load_state_dict(initial,strict=True)
    if mode not in ("equal","practice"):
        def policy(_,args,out):return present(out,mode,mean)
        net.intent.register_forward_hook(policy)
    return net


def permission(actions,types):
    # The split of a route follows permission. Sum over the actual four output probabilities.
    ok=torch.logsumexp(actions[:,[0,2,3]],1)
    return -(torch.where(types==1,actions[:,1],ok)).mean()


def learn(net,prior,views,mode):
    goals=[r[1]for r in prior]+[views[1]]
    seen=[]
    def outputs(_,args,out):seen.append(out[0])
    hook=net.register_forward_hook(outputs)
    try:
        loss,row=parent.lesson(net,prior,views,"equal")
    finally:hook.remove()
    assert len(seen)==3 and all(len(g)==32 for g in goals)
    teach=torch.stack([permission(p,y)for p,y in zip(seen,goals,strict=True)]).mean()
    assert torch.isfinite(teach)
    if mode in ("practice","together"):loss=loss+.25*teach
    row.update(permission=round(teach.detach().item()*1.e6),combined=round(loss.detach().item()*1.e6))
    return loss,row


@torch.no_grad()
def calibration(net,i,material):
    """First 512 practice steps only, before treatment, one observation per line."""
    paths,quotes=material
    sums=[]
    def measure(_,args,out):
        assert out.shape==(32,3)
        sums.append(adjustment(out.double()).sum().item())
    hook=net.intent.register_forward_hook(measure)
    try:
        for t,k in enumerate((parent.stream(i)*4)[:512]):
            cycle=t//128
            for j in (cycle%2,2):net(paths[k][j][0])
            net(parent.sample(i,k,cycle,"equal",quotes)[0])
    finally:hook.remove()
    assert len(sums)==1536 and all(math.isfinite(x)and x>=0 for x in sums)
    return math.fsum(sums)/(32*len(sums)),parent.pin(sums)
