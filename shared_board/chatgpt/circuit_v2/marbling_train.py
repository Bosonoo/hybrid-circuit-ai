"""SABLE training. Never accepts a class target as a model input."""
from pathlib import Path
import math
import os
import sys
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w
import seafold_trial as first
import marbling_cell as cell

SIZE=1024
BATCH=8
LENGTH=768
SALT=456071
MORE=546859
LOOK=.25
CLIP=1.
TEACH=.35
PROGRAM=("marbling_cell","marbling_train")


def files():
    return {name:w.digest(Path(__file__).resolve().parent/(name+".py"))for name in PROGRAM}


def source(base,p,device):
    info=w.prepare(base,device)
    cfg=w.read(p/"deck.json")
    assert info["seed"]==cfg["seed"]in (1,2,3)
    assert info["weights"]==w.PARENTS[cfg["seed"]-1]
    assert set(cfg["payload"])=={"dialogue.i16","forecast.i16","branches.json"}
    for k,v in cfg["payload"].items():assert w.digest(p/k)==v
    return info,cfg


def raw(p,cfg,device):
    def block(name,*shape):
        data=np.fromfile(p/name,dtype="<i2")
        assert data.size==math.prod(shape)
        return torch.from_numpy(data.reshape(*shape)).long()
    x=block("dialogue.i16",SIZE,BATCH,LENGTH)
    v=block("forecast.i16",SIZE,BATCH,5,11)
    spots=v[:,:,:,0]
    assert x[:,:,0].eq(0).all()and x[:,:,1].eq(1).all()
    assert x.min()==0 and x.max()<4096 and not ((x>=4)&(x<8)).any()
    assert ((x.gather(2,spots)==2)==(spots>0)).all()and int((spots>0).sum())==cfg["calls_total"]
    for j,n in enumerate(cell.HEADS):
        m=v[:,:,:,1+j]
        assert (((m>=0)&(m<n))|(m==-100)).all()
    assert (spots.gt(0)==v[:,:,:,4].ne(-100)).all()
    pos=v[:,:,:,5]
    assert pos[:,:4].gt(0).all()and not pos[:,4:].any()
    assert pos[:,:4,0].equal(spots[:,:4,0])and pos[:,:4,-1].lt(spots[:,:4,1]).all()
    assert pos[:,:4].diff().gt(0).all()
    for j,n in enumerate(cell.PLAN):
        m=v[:,:,:,6+j]
        assert (((m>=0)&(m<n))|(m==-100)).all()
        t=max(j-2,0)
        assert m[:,:4,t:].ge(0).all()and m[:,:4,:t].eq(-100).all()and m[:,4:].eq(-100).all()
    # End of turn (3) is itself a prediction. Read no teacher prefix
    # from beyond t for a prediction at t.
    b=x.eq(2).int().cumsum(2)*2-x.eq(3).int().cumsum(2)
    # Each owner's end makes this -1, each response marker makes it +1.
    assert (b.abs()<=1).all()and (b[:,:,-1]==0).all()
    teach=torch.roll(x,-1,2).masked_fill(b!=1,-100)
    assert ((teach>=8)|(teach==3)|(teach==-100)).all()
    assert int(teach.ne(-100).sum())==cfg["answers"]
    return x.to(device),teach.to(device),v.to(device)


def build(base,info,arm,device,fast):
    parent=w.build(base,info,device,fast).requires_grad_(False)
    torch.manual_seed(SALT+info["seed"])
    model=cell.Author(parent,arm,fast).to(device)
    active=model.enabled().requires_grad_(True)
    assert sum(q.numel()for q in model.intent.parameters())==MORE
    assert sum(q.numel()for q in active.parameters())==w.CHANGE+MORE
    return model,active


def detached(a):return tuple(tuple(x.detach()for x in q)for q in a)


@torch.no_grad()
def self_test(model,x):
    u=x[0,:2,:16].contiguous()
    assert len(u)==2
    s=model.initial(2)
    expected,after=model.writer(u,s[:-1])
    got,held=model(u,s)
    assert torch.equal(expected,got)
    assert all(torch.equal(a,b)for y,z in zip(after,held[:-1],strict=True)
               for a,b in zip(y,z,strict=True))
    assert held[-1][0].abs().max()<=1.00001 and held[-1][1].abs().max()<=1.00001
    # Independently test a reset inside the input, the feedback path at
    # nonzero initial state, and a true response changing no account.
    z=torch.zeros_like(u)
    z[:,0]=2
    z[:,1:]=17
    _,extra=model(z,held)
    assert torch.equal(extra[-1][0],held[-1][0])
    cleared=torch.zeros_like(z)
    _,clean=model(cleared,extra)
    assert not clean[-1][0].any()and not clean[-1][1].any()
    return w.stamp([float(got.sum()),float(held[-1][0].sum()),float(held[-1][1].sum())])


def targets(hint,arm,num):
    # All active story rows have identical phase masks. Shift by one
    # without shifting or resampling any input, state or owner label.
    assert num in (2,4)
    source=hint[:num,:,6:]
    return source.roll(1,0)if arm=="crossed"else source


def step(model,weights,opt,token,y,hint,state,n):
    phase=max(0.,(n-24)/(SIZE-24))
    opt.param_groups[0]["lr"]=.0003*min(1.,n/24)*(.1+.9*.5*(1+math.cos(math.pi*phase)))
    opt.zero_grad(set_to_none=True)
    with torch.autocast(token.device.type,dtype=torch.bfloat16,enabled=token.is_cuda):
        logits,tail,p,writer=model.stage(token,state,True)
        idx=hint[:,:,0]
        current=p.gather(1,idx.unsqueeze(2).expand(-1,-1,cell.D))
        # This separate training projection is downstream of all language logits.
        diagnostics=model.intent.teacher(current).float().split(cell.HEADS,-1)
        num=2 if len(token)==2 else 4
        pos=hint[:num,:,5]
        points=writer[:num].gather(1,pos.unsqueeze(2).expand(-1,-1,writer.shape[-1]))
        forecasts=weights["predict"](points).float().split(cell.PLAN,-1)
    on=y.ne(-100)
    loss=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),ignore_index=-100,reduction="none")
    spoken=(loss.view_as(y).sum(1)/on.sum(1).clamp_min(1)).mean()
    label=hint[:,:,1:5]
    aux=sum(F.cross_entropy(z.flatten(0,1),label[:,:,j].flatten(),ignore_index=-100,reduction="sum")
            for j,z in enumerate(diagnostics))/label.ne(-100).sum().clamp_min(1)
    active=idx.ne(0)
    truth=targets(hint,model.arm,num)
    look=sum(F.cross_entropy(z.flatten(0,1),truth[:,:,j].flatten(),ignore_index=-100,reduction="sum")
             for j,z in enumerate(forecasts))/truth.ne(-100).sum().clamp_min(1)
    total=spoken+TEACH*aux+(0. if model.arm=="plain"else LOOK)*look
    total.backward()
    norm=torch.nn.utils.clip_grad_norm_(weights.parameters(),CLIP,error_if_nonfinite=True)
    accept=model.intent
    grads=[float(q.weight.grad.norm())for q in (accept.take,accept.observe,accept.use,accept.returning,accept.teacher,accept.here,accept.there)]
    if n in (1,2,64,65,74,512,SIZE):
        assert all(q.grad is None for q in model.parameters()if not q.requires_grad)
        assert any(q.grad is not None and q.grad.abs().max()>0 for q in weights["active"]["inherited"].parameters())
        assert grads[3]>0 and grads[4]>0
        if n==1:assert grads[5:]==[0.,0.]
        if n>1:assert min(grads)>0
        gp=float(weights["predict"].weight.grad.norm())
        assert (gp==0.)==(model.arm=="plain")
    choice=logits.detach().argmax(-1)
    exact=int((choice.eq(y)|~on).all(1).sum())
    stamp=choice.masked_fill(~on,0).cpu().to(torch.int16).numpy().tobytes()
    opt.step()
    return detached(tail),dict(n=n,text=float(spoken.detach()),aux=float(aux.detach()),
          plan=float(look.detach()),targets=int(truth.ne(-100).sum()),calls=int(active.sum()),
          grad=grads,norm=float(norm),exact=exact,words=w.hashlib.sha256(stamp).hexdigest())


def warmup(batch):
    # The first two histories with a real role target. Never a subset of the exam.
    x,y,h=batch
    group=[]
    for k in range(3):
        sel=h[k,:,:,1].ge(0).any(1).nonzero().flatten()[:2]
        assert len(sel)==2
        group.append((x[k,sel],y[k,sel],h[k,sel]))
    return tuple(torch.stack(v)for v in zip(*group))


def train(base,p,device,arm,phase,smoke=False):
    assert sys.flags.isolated and not sys.flags.optimize
    assert arm in cell.ARMS and phase in ("pre","fit")
    assert (device=="cpu"and smoke)or(device=="cuda"and sys.platform=="linux")
    before=time.monotonic()
    w.disk(p)
    info,cfg=source(base,p,device)
    model,weights=build(base,info,arm,device,device=="cuda")
    model.train()
    batch=raw(p,dict(cfg,calls_total=sum(cfg["calls"])),device)
    x,y,hint=warmup(batch)if smoke else batch
    size=x.size(1)
    parity=self_test(model,x)
    split=1 if smoke else 64
    more=2 if smoke else 10
    mode=dict(seed=info["seed"],arm=arm,device=device,sample=smoke,input=w.digest(p/"deck.json"),
         course=w.digest(base/"manifest.json"),parent=w.flat(model.writer),params=w.CHANGE+MORE,
         immutable=w.flat(model,weights),files=files(),batch=size,split=split,steps=x.size(0),
         parity=parity,original=w.flat(weights),version=str(torch.__version__),teacher=TEACH,forecast=0. if arm=="plain"else LOOK)
    assert mode["parent"]==info["weights"]
    # Train-only. No predictor tensors in the policy file or exam.
    head=torch.nn.Linear(model.writer.d,sum(cell.PLAN)).to(device)
    allfit=torch.nn.ModuleDict(dict(active=weights,predict=head))
    mode["probe"]=sum(v.numel()for v in head.parameters())
    opt=torch.optim.AdamW(allfit.parameters(),lr=0.,betas=(.9,.95),weight_decay=.01,fused=device=="cuda")
    trace=[]
    out=p/(("sample_"if smoke else "author_")+arm)
    if phase=="pre":
        out.mkdir(exist_ok=False)
        state=model.initial(size)
        low=1
        high=split+more
    else:
        state,old=first.restore(out,mode,allfit,opt,device)
        low=split+1
        high=x.size(0)
    w.sync(device)
    ready=time.monotonic()
    elapsed=[]
    for j in range(low,high+1):
        if j%64==1:w.disk(p)
        start=time.monotonic()
        state,z=step(model,allfit,opt,x[j-1],y[j-1],hint[j-1],state,j)
        w.sync(device)
        elapsed.append(time.monotonic()-start)
        trace.append(z)
        if j==split:
            anchor=first.proof(allfit,opt,state)
            saved=dict(method=mode,at=j,model=allfit.state_dict(),opt=opt.state_dict(),live=state,
                    random=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state()if device=="cuda"else None)
            with (out/"saved.pt").open("xb")as file:torch.save(saved,file)
            del saved
            checkpoint=w.digest(out/"saved.pt")
        if j==split+more:
            witness=first.proof(allfit,opt,state)
            if phase=="fit":
                anchor,checkpoint=old["anchor"],old["checkpoint"]
                assert old["updates"][-more:]==trace[:more] and witness==old["witness"]
        if j in (1,2,3,64,74,128,256,512,768,SIZE):
            print(arm,phase,j,round(z["text"],5),round(z["aux"],5),round(elapsed[-1],4),flush=True)
    assert w.flat(model,weights)==mode["immutable"]
    final=w.flat(weights)
    assert final!=mode["original"]
    if phase=="fit":assert w.dump_flat(out/"active.f32",weights)==final
    r=dict(method=mode,anchor=anchor,witness=witness,checkpoint=checkpoint,trained=final,
           updates=trace,times=elapsed,setup=ready-before,seconds=time.monotonic()-before)
    w.write(out/(phase+".json"),r)


if __name__=="__main__":
    start=Path(sys.argv[1]).resolve()
    root=Path(sys.argv[2]).resolve()
    train(start,root,sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6]=="sample")
