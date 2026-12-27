"""QUARRY. Equal-budget five-turn practice with one matched inlet."""
from pathlib import Path
import hashlib, itertools, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as p
from bobbin_teach import torch, nn, F, u, c, ctl, RATE, LOSS, N
from hemstitch_cases import labelled

import quarry_cases as q
from patchwork_teach import PINS as PRIOR

PINS=(
    ("733803f1c8778e2107c712c89a9405e3cdece27da206880b02d0d7a39110358b",
     "f25212230747ad1b643d3487a8dd38bc2f756a255dde85a4ddcc63bf24e4403a",
     "d4c6f9452660417f9451c0a3f5c1037a089bd4345658beee59932d4f8ae52711",
     "9e33c20a6e25bb853a32a08134e9555d8c64f5c389daa9a3f06b1d29e0050f5b"),
    ("27a1a401498c3bab5b816f2c73e3cf4331c30927b59d07c5a7093e4975add3c2",
     "aed2b465f1c5bb545e1a2fcd17b790269bcf6e40df3e7dd07bef6fd63b39a0b1",
     "f6d1336b85517dfd47aa9c40866f9be3f70211aa51f7ed87a59093c5d79ebd80",
     "189063a3637efa481b79eb643d77f5d79510965568b059246ec20b04b83e89b5"),
    ("6310d5c8b0ef87902c98b05f747b6527bb8e1e1f20acc750bec129929c4a36cd",
     "2b33cda2fe55b8a8959477befdb4afd2cc2fc026d63d0439a032bdd42cb38c6c",
     "4efd4c0d96c7f2aa7f7a3e77190ec61aff6d917cb1fdc08de6049b7eac3c3ed5",
     "27efbfa4a395cc1c8754ca7e2d8715094c6b82e1a901878c672c69e296ec685e"),
)
assert all(held[3:5]==own[:2]for held,own in zip(PRIOR,PINS,strict=True))
SLOTS=5


def voltage(core,tokens,drive,depth,previous=None):
    """One hook. The layer-three inlet follows the RIVET deposit on that beat.
    The layer-twelve inlet follows the last-layer read on that beat.
    Neither changes the write permission, the readout rule or the clock.
    """
    assert depth in (3,12)and len(core.base.layers)==12
    if depth==12:return u.voltage(core,tokens,drive,previous)
    assert drive.shape==(*tokens.shape,640)
    def add(layer,args):
        v,mem,reset=args
        scale=(v.square().mean(-1,keepdim=True)+1.e-5).sqrt()
        return v+u.SCALE*scale*drive,mem,reset
    handle=core.base.layers[depth-1].register_forward_pre_hook(add)
    try:return u.base.voltage(core,tokens,previous)
    finally:handle.remove()


def packet(i,j,lex,s,device,arm):
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    # Slots are padded after the last request. Their observations and targets
    # cannot affect an earlier state. The ordinary writer never sees a slot ID.
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0] if req else "Blank." for req in owners])
    width=seen[2].shape[-1]
    destination=torch.full((len(owners),width),width,dtype=torch.long)
    focus=[]; routes=[]; depth=[]
    for k,req in enumerate(owners):
        if req is None:
            focus.append(-100);routes.append(-100);depth.append(-100)
            continue
        line,reply,kind,roles,writes=req
        for a,b in labelled(line,writes)[1]:destination[k,a]=b
        query=bool(roles)and kind!=c.CANCEL
        focus.append(ctl.pattern.findall(line).index(roles[0])if query else -100)
        routes.append(1 if not reply else (2 if kind in c.SHORT or kind==p.WORD else 0))
        depth.append(int(kind=="place") if kind in c.SHORT else -100)
    def to_gpu(a):return a.to(device)
    info=tuple(map(to_gpu,seen))
    targets=(to_gpu(destination),*(torch.tensor(v,device=device)for v in (focus,routes,depth)))
    # Equivalent to the unpadded labels in batch order, including each stop.
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,targets,marker


def check_manifest(rows,i,arm):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    k=2*int(arm.endswith('wide'))
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1][k:k+2]


def learn_floor(net,info,targets):
    pending,indices,route,hops=targets
    bank=net.initial(N)
    currents=[]; modes=[]; write=[]; focus=[]
    for k in range(SLOTS):
        seen=tuple(t[k::SLOTS]for t in info)
        bank,(sig,mode),(prob,logits,query)=u.contact(net,bank,seen)
        currents.append(sig);modes.append(mode);write.append(prob);focus.append(logits)
    w=torch.stack(write,1).flatten(0,1)
    hold=(1.-w.sum(-1,True)).clamp_min(1.e-7)
    weight=torch.where(pending==w.size(-1),1.,10.)*info[2]*route.ne(-100)[:,None]
    picked=torch.cat((w,hold),-1).gather(-1,pending.unsqueeze(-1)).squeeze(-1)
    pen=-(weight*picked.clamp_min(1.e-7).log()).sum()/weight.sum()
    m=torch.stack(modes,1)
    z=m.flatten(0,1)
    q=F.cross_entropy(torch.stack(focus,1).flatten(0,1),indices)
    edge=F.cross_entropy(z[:,:3],route)
    subset=hops>=0
    second=F.binary_cross_entropy_with_logits(z[subset,3],hops[subset].float())
    return torch.stack(currents,1),m,(pen,q,edge,second)


def step(net,part,opt,packet,j,arm,depth,identity=False):
    x,(row,t,request,y,g),info,targets,marker=packet
    for group,best in zip(opt.param_groups,(*RATE,RATE[-1]),strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,other=learn_floor(net.floor,info,targets)
    evidence=net.inlet(sig.flatten(0,1),info,arm).reshape(len(x),SLOTS,640)
    electrical,enabled,begin=u.emit(x,evidence)
    # Check the mask against the independent formatter only after making it.
    assert enabled.sum()==len(t) and enabled[row,t].all()
    assert torch.equal(begin[row,t]-1,request)
    if identity:
        with torch.no_grad():
            r=net.writer(x[:2,:50])
            check=voltage(net.writer,x[:2,:50],electrical[:2,:50],depth)
            assert torch.equal(r[0],check[0])
            assert all(torch.equal(a,b)for p,q in zip(r[1],check[1],strict=True)
                       for a,b in zip(p,q,strict=True))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=voltage(net.writer,x,electrical,depth)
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
