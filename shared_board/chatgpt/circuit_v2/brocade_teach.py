"""BROCADE. Training-only formatter, losses and signed case manifests."""
from pathlib import Path
import sys,hashlib,itertools,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cell as u
from brocade_cell import torch,nn,F
import brocade_cases as c
import brocade_verify as ctl
from hemstitch_cases import labelled

PINS=(
 ("8ca7fc32ade7e2e66d52c46ad9553ef347d8189dc7f2fe8494b6dd9c0ff153ef",
  "7b69fd7baea0aafc0726233c17b640d6f4f699140549b23c095a02ef035a863f",
  "6a0338b14b1838a2170da452c652d39ed3989d2f38af73d66eade3eeb6e0f8aa"),
 ("a30e6d862e1a88927b6d19e333789380442304b5442abb5cd3047f8cd2be08c9",
  "cfe9ab3e5cc7728a4297f2f1aed6c55d61f66c56431cbc02a9683a6cee350337",
  "aa8abc10cbe448a8c2f21db9ccf5908ffb82f4b70e82a5b1c27909215d0b8186"),
 ("c90feb0687759f03de1b053814db3b1bf72a385790b80b86c72937257481a053",
  "e08196c688b53f4c46c422011414334dd5a7afb57261a8b03bc448b78e4e137b",
  "d9c51589713190aba394b8fd9aadbf61e96331302d4e068e8466d848d3238670"))
RATE=(.0003,.001,.003)
LOSS=(1.,.35,.7,.3,.2,.1,.3)
N=8


def packet(i,j,lex,s,device):
    batch=c.train(i,j)
    rows=[lex.package(v)for v in batch]
    n=len(batch)
    size=32*((max(len(x[0])for x in rows)+31)//32)
    assert n==N and size<=224
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    # Slots are padded after the last request. Their observations and targets
    # cannot affect an earlier state. The ordinary writer never sees a slot ID.
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(4-len(row))for row in batch]))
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
        routes.append(1 if not reply else (2 if kind in c.SHORT else 0))
        depth.append(int(kind=="place") if kind in c.SHORT else -100)
    def to_gpu(a):return a.to(device)
    info=tuple(map(to_gpu,seen))
    targets=(to_gpu(destination),*(torch.tensor(v,device=device)for v in (focus,routes,depth)))
    # Equivalent to the unpadded labels in batch order, including each stop.
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<4).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,targets,marker


def check_manifest(rows,i):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1][1:]


def learn_floor(net,info,targets):
    pending,indices,route,hops=targets
    bank=net.initial(N)
    currents=[]; modes=[]; write=[]; focus=[]
    for k in range(4):
        seen=tuple(t[k::4]for t in info)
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


def step(net,part,opt,packet,j,active,identity=False):
    x,(row,t,request,y,g),info,targets,marker=packet
    for group,best in zip(opt.param_groups,RATE,strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,other=learn_floor(net.floor,info,targets)
    if identity:
        with torch.no_grad():
            r=net.writer(x[:2,:50])
            check=u.voltage(net.writer,x[:2,:50])
            assert torch.equal(r[0],check[0])
            assert all(torch.equal(a,b)for p,q in zip(r[1],check[1],strict=True)
                       for a,b in zip(p,q,strict=True))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x)
    raw=original[row,t].float()
    scores,choice=net.relay(v[row,t],raw,x[row,t],sig[row,request],m[row,request],active)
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
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.floor,part.relay))
    opt.step()
    matches=scores.argmax(1)==y
    return dict(j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
