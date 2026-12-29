"""PAIRWORK. Optimize in a restricted space and restore standard weights before any exam."""
from pathlib import Path
import math, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worksheet_teach import (torch,nn,F,forward,exact,POINTS,STEPS,N,DOMAINS,recent,means,fingerprint)
from torch.nn.utils import parametrize

RATES=(.00003,.0001)
RANK=16
ADJUST=12*9*640*RANK
TAPS=("drive","port","mix","back")


class Offset(nn.Module):
    def __init__(self, shape, rng):
        super().__init__()
        out, cols = shape
        self.register_buffer("basis",(torch.randint(2,(RANK,cols),generator=rng).float()-.5)*.5)
        self.left=nn.Parameter(torch.zeros(out,RANK))

    def forward(self, weight):
        # Exact signed powers of two. Double for the short contraction, with
        # one conversion at the end. Autocast must not reduce the contraction.
        with torch.autocast("cuda",enabled=False):
            correction=self.left.double()@self.basis.double()
            return weight+correction.to(dtype=weight.dtype)


def stages(net):
    layers=net.writer.base.layers
    assert len(layers)==12
    for i, layer in enumerate(layers):
        for name in TAPS:
            yield i, f"l{i:02}_{name}",getattr(layer,name)


def attach(net, i):
    assert not any(p.requires_grad for p in net.parameters())
    generator=torch.Generator(device="cpu").manual_seed(839591+i)
    groups=[nn.ParameterDict()for _ in RATES]
    basis={}
    for layer,name,linear in stages(net):
        original=linear.weight
        assert original.dtype==torch.float32 and not parametrize.is_parametrized(linear)
        move=Offset(original.shape,generator).to(original.device)
        basis[name]=move.basis
        parametrize.register_parametrization(linear,"weight",move)
        assert torch.equal(linear.weight,original)
        groups[int(layer==11)][name]=move.left
    part=nn.ModuleList(groups)
    assert len(basis)==48 and sum(p.numel()for p in part.parameters())==ADJUST
    assert {id(p)for p in net.parameters() if p.requires_grad}=={id(p)for p in part.parameters()}
    return part,fingerprint(basis)


@torch.no_grad()
def fold(net):
    for _,name,linear in stages(net):
        assert parametrize.is_parametrized(linear,"weight")
        target=linear.weight.detach().clone()
        parametrize.remove_parametrizations(linear,"weight",leave_parametrized=True)
        assert torch.equal(linear.weight,target) and not parametrize.is_parametrized(linear)
    assert not any(p.requires_grad for p in net.parameters())


def step(net,part,opt,sample,j,device="cuda"):
    for g,lr in zip(opt.param_groups,RATES,strict=True):
        g["lr"]=lr*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/STEPS))
    opt.zero_grad(set_to_none=True)
    data=tuple(v.to(device)for v in sample[1:-1])
    (raw,choice,scores),inputs,sig,(a,b,req,target,route)=forward(net,data,device=="cuda")
    tags=sample[-1].to(device)
    assert tags.shape==target.shape
    dialog=a<6
    assert dialog.any() and (~dialog).any()
    parts=[means(F.cross_entropy(q,y,reduction="none"),tags,'balanced')
           for q,y in ((scores,target),(raw,target),(choice,route))]
    cost=parts[0]+.35*parts[1]+.7*parts[2]
    assert torch.isfinite(cost) and torch.isfinite(scores).all()
    cost.backward()
    group=torch.stack([torch.stack([p.grad.detach().float().norm()for p in block.parameters()
                       if p.grad is not None]).norm()for block in part])
    earliest=torch.stack([p.grad.detach().float().norm()for k,p in part[0].items() if k.startswith('l00_')]).norm()
    if j==1:
        assert group.min()>0 and earliest>0 and torch.isfinite(group).all()
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in part.parameters())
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
