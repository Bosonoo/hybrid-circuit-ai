"""Match SPOTLIGHT's parameterisation. Change only what is penalised on the course."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spotlight_cell import Filter,torch,F,PARAMS,expanded,loss,inspect


def share(w,labels,heard):
    inside=labels.eq(1)&heard
    total=(w*heard).sum(1)
    wanted=(w*inside).sum(1)
    # Full withdrawal is a distinct objective. Zero denominators contribute
    # no gradient to the absent fraction. The original loss still applies.
    ratio=(wanted+1.e-12)/(total+1.e-12)
    leave=1.-(w*heard).amax(1)
    return torch.where(inside.any(1),-ratio.log(),-(leave+1.e-7).log()).mean()


def feedback(model,x,heard,labels,mode):
    assert mode in ("both","share")
    _,g,r=model.currents(x,heard,torch.zeros_like(heard),model.initial(len(x))[0],"both")
    w=expanded(g,r)
    score=loss(w,labels,heard)
    if mode=="share":score=score+share(w,labels,heard)
    return score,w.detach()
