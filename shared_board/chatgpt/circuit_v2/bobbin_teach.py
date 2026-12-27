"""BOBBIN. Exactly BROCADE's labels, course and losses. Current from the start of the answer."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_cell as u
from bobbin_cell import torch,nn,F
from brocade_teach import packet,learn_floor,check_manifest,c,ctl,PINS,LOSS,RATE,N


def step(net,part,opt,packet,j,arm,identity=False):
    x,(row,t,request,y,g),info,targets,marker=packet
    for group,best in zip(opt.param_groups,(*RATE,RATE[-1]),strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,other=learn_floor(net.floor,info,targets)
    evidence=net.inlet(sig.flatten(0,1),info,arm).reshape(len(x),4,640)
    electrical,enabled,begin=u.emit(x,evidence)
    # Check the mask against the independent formatter only after making it.
    assert enabled.sum()==len(t) and enabled[row,t].all()
    assert torch.equal(begin[row,t]-1,request)
    if identity:
        with torch.no_grad():
            r=net.writer(x[:2,:50])
            check=u.voltage(net.writer,x[:2,:50],electrical[:2,:50])
            assert torch.equal(r[0],check[0])
            assert all(torch.equal(a,b)for p,q in zip(r[1],check[1],strict=True)
                       for a,b in zip(p,q,strict=True))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    raw=original[row,t].float()
    scores,choice=net.relay(v[row,t],raw,x[row,t],sig[row,request],m[row,request],True)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    main=sum(obj[p].mean()for p in parts)/3
    branch=sum(teach[p].mean()for p in parts)/3
    items=(main,F.cross_entropy(raw,y),branch,*other)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.floor,part.relay,part.inlet.send))
    if j==2:
        assert torch.isfinite(part.inlet.entry.weight.grad).all()
        assert torch.isfinite(part.inlet.send.weight.grad).all()
        assert min(float(p.grad.abs().sum())for p in part.inlet.parameters())>0
    opt.step()
    matches=scores.argmax(1)==y
    return dict(j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
