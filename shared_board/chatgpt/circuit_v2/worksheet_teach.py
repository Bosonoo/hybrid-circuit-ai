"""WORKSHEET. Identical evidence and trajectories. Vary three mean loss weights only."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from openhouse_teach import (torch,forward,vector,exact,nn,F,ADJUST,POINTS,trainable,fixed,STEPS,
                            RATES,N,fingerprint,recent)
from worksheet_cases import DOMAINS

WEIGHTS=dict(balanced=(.25,.25,.25,.25),reading=(.55,.10,.10,.25),numbers=(.10,.55,.10,.25))
ARMS=tuple(WEIGHTS)


def means(values,tags,arm):
    rules=WEIGHTS[arm]
    assert len(DOMAINS)==len(rules)==4 and abs(sum(rules)-1.)<1.e-9
    assert values.shape==tags.shape
    return sum(values[tags==k].mean()*w for k,w in enumerate(rules))


def step(net,part,opt,sample,j,arm,device="cuda"):
    for g,lr in zip(opt.param_groups,RATES,strict=True):
        g["lr"]=lr*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/STEPS))
    opt.zero_grad(set_to_none=True)
    data=tuple(v.to(device)for v in sample[1:-1])
    (raw,choice,scores),inputs,sig,(a,b,req,target,route)=forward(net,data,device=="cuda")
    tags=sample[-1].to(device)
    assert tags.shape==target.shape
    dialog=a<6
    assert dialog.any() and (~dialog).any()
    parts=[means(F.cross_entropy(q,y,reduction="none"),tags,arm)
           for q,y in ((scores,target),(raw,target),(choice,route))]
    cost=parts[0]+.35*parts[1]+.7*parts[2]
    assert torch.isfinite(cost) and torch.isfinite(scores).all()
    cost.backward()
    group=torch.stack([torch.stack([p.grad.detach().float().norm()for p in block.parameters()
                       if p.grad is not None]).norm()for block in part])
    earliest=torch.stack([p.grad.detach().float().norm()for p in net.writer.base.layers[0].parameters()]).norm()
    if j==1:
        assert group.min()>0 and earliest>0 and torch.isfinite(group).all()
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert net.returning.weight.grad.norm()>0
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    result={}
    with torch.no_grad():
        if j in POINTS:
            strict=exact(net.treadle,*inputs)
            precise=recent.project(net.relay,strict,raw,sig)
            result.update(delta=float((choice-strict).abs().max()),
                          disagreed=int((precise.argmax(1)!=scores.argmax(1)).sum()))
        hit=scores.argmax(1)==target
        start=inputs[2]&dialog
        final=(req>=4)&dialog
        assert torch.isfinite(group).all()
        result.update(j=j,sample=sample[0],ticks=data[0].numel(),live=int((data[0]!=0).sum())+N,
           pieces=len(target),correct=int(hit.sum()),chat=int(dialog.sum()),written=int(hit[dialog].sum()),
           starts=int(start.sum()),began=int(hit[start].sum()),later=int(final.sum()),kept=int(hit[final].sum()),
           raw=int((raw.argmax(1)==target).sum()),sources=int((choice.argmax(1)==route).sum()),
           cost=float(cost),terms=[float(v)for v in parts],grad=float(norm),norms=group.tolist(),first=float(earliest))
        for k,domain in enumerate(DOMAINS):
            mask=tags==k
            result[domain]=int(mask.sum())
            result["hit_"+domain]=int((hit&mask).sum())
        assert sum(result[d]for d in DOMAINS)==result["pieces"]
    opt.step()
    if j in (1,640)or 100<=j<=110:
        result.update(gradients=fingerprint({n:p.grad for n,p in part.named_parameters() if p.grad is not None}),
                      model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        assert all(int(s["step"])==j for s in opt.state.values())
    return result
