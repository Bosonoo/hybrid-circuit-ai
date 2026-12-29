"""OPENHOUSE. Same recurrent transition through a full exchange. No answer branch in deployment."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from openhouse_intake import torch,N,SLOTS,STEPS,t,fingerprint
from playhouse_teach import u,recent,nn,F,answer
from intermission_cell import edge

RATES=(.00001,.0001,.0003)
ADJUST=49754389
POINTS=(1,100,110,320,STEPS)


def trainable(net):
    groups=[{}for _ in RATES]
    for name,p in net.named_parameters():
        if name.startswith("writer.base.layers."):
            n=1 if name.startswith("writer.base.layers.11.")else 0
        elif (name.startswith(("writer.goal.","writer.trace.","returning."))and
              not name.startswith("writer.goal.filter.")):n=1
        elif name.startswith(("relay.","treadle.")):n=2
        else:continue
        assert "__"not in name
        groups[n][name.replace(".","__")]=p
    part=nn.ModuleList(nn.ParameterDict(g)for g in groups)
    assert sum(v.numel()for v in part.parameters())==ADJUST
    return part


def fixed(net,part):
    ids=set(map(id,part.parameters()))
    data={k:p for k,p in net.named_parameters()if id(p)not in ids}
    assert len(data)+len(ids)==len(list(net.parameters()))
    return fingerprint(data)


def vector(corr,x,h,start,offer,rounds=6):
    # A Jacobi pass introduces one additional earlier position within each reply.
    # At reply onset every influence from the preceding line is identically zero.
    assert start[0]and h.shape==(len(x),17) and offer.shape==(len(x),1)
    trace=x.new_zeros(len(x),15)
    for _ in range(rounds):
        prior=F.pad(trace[:-1],(0,0,1,0))*(~start[:,None])
        y=corr(x,prior)[0]+edge.excitation(x,prior,"forward")*offer
        y=y+h*start[:,None]
        trace=y.softmax(1)[:,2:]
    return y


@torch.no_grad()
def exact(corr,x,h,start,offer):
    offsets=torch.where(start)[0]
    assert offsets[0]==0
    lengths=F.pad(offsets[1:],(0,1),value=len(x))-offsets
    trace=x.new_zeros(len(offsets),15)
    result=torch.empty_like(h)
    for t0 in range(int(lengths.max())):
        active=t0<lengths
        idx=(offsets+t0).clamp_max(len(x)-1)
        scores=corr(x[idx],trace)[0]+edge.excitation(x[idx],trace,"forward")*offer[idx]
        if t0==0:scores=scores+h[idx]
        trace=scores.softmax(1)[:,2:]
        result[idx[active]]=scores[active]
    return result


def forward(net,row,half):
    x,y,g,idx,sig,m,prior,drive,off=row
    enabled=y>=0
    current,live,begin=u.emit(x,drive)
    assert torch.equal(enabled,live)and torch.equal(begin[enabled]-1,idx[enabled])
    a,b=torch.where(enabled)
    req=idx[a,b]
    # Recurrent slow return enters before the last sensory drive as in the serial author.
    with t.sim.model.routed(net,"slow"),torch.autocast("cuda",dtype=torch.bfloat16,enabled=half):
        logits,_,volt=u.voltage(net.writer,x,current)
    raw=logits[a,b].float()
    signals=sig[a,req]
    features=answer(net,x[a,b],volt[a,b],prior[a,req],signals,m[a,req])
    inputs=(*features,off[a,req])
    choice=vector(net.treadle,*inputs)
    scores=recent.project(net.relay,choice,raw,signals)
    return (raw,choice,scores),inputs,signals,(a,b,req,y[a,b],g[a,b])


def means(values,new):
    return .75*values[new].mean()+.25*values[~new].mean()


def step(net,part,opt,sample,j,device="cuda"):
    for g,lr in zip(opt.param_groups,RATES,strict=True):
        g["lr"]=lr*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/STEPS))
    opt.zero_grad(set_to_none=True)
    data=tuple(v.to(device)for v in sample[1:])
    (raw,choice,scores),inputs,sig,(a,b,req,target,route)=forward(net,data,device=="cuda")
    dialog=a<6
    assert dialog.any() and (~dialog).any()
    parts=[means(F.cross_entropy(q,y,reduction="none"),dialog)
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
    opt.step()
    if j in (1,640)or 100<=j<=110:
        result.update(gradients=fingerprint({n:p.grad for n,p in part.named_parameters() if p.grad is not None}),
                      model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        assert all(int(s["step"])==j for s in opt.state.values())
    return result
