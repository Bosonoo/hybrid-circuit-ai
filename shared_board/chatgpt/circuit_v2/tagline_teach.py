"""TAGLINE. Specialised supervision only in the practice path of the existing command layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import hallpassr_cases as c
from tagline_cell import inputs,ARMS
import ballotboxr_teach as guide
from ballotboxr_teach import schedule,pin,fingerprint,views

PINS=("1de108ba15685d24a31561b16316d155e62f6595b25d031d12d9113715434102",
      "9b0a4ec04c9c954b07114bcbe4ac59044076d8a2064e3260813863d579806e49",
      "9a3915559e24f17ea9fc8d9634c564d520afcdfc3f9777579949a5eef36d96bd")
N=300


@torch.no_grad()
def packets(s,net,before,i,a,earlier,watch):
    primary,marked=earlier
    raw=c.data(i,primary)
    seq=[(s,y)for s,y,*_ in raw]
    assert pin(seq)==PINS[i-1] and a in ARMS
    tags=dict(lessons=pin(raw),course=pin(seq),unique=len(set(v for v,y in seq)),
              words=sum(len(c.pattern.findall(v))for v,y in seq),characters=sum(len(v)for v,y in seq),
              order=pin(schedule(i)),spans=pin(marked))
    result=[]
    for k in range(0,len(seq),N):
        if k%(8*N)==0:watch()
        examples=seq[k:k+N]
        x,_,valid=s.lines([u[0]for u in examples])
        pack,address=views(net,x,valid)
        expected=before(*pack)[0]
        if k==0:
            logits,old=net(x,valid)
            assert torch.equal(logits,pack[-1])and torch.equal(old,address)
        y=torch.tensor([v for u,v in examples])
        target=torch.zeros_like(valid)
        for t in range(N):
            r,m=divmod(k+t,30)
            if m>=22:
                lo,hi=raw[k+t][2]
                if lo>=0:
                    assert hi>lo
                    target[t,lo:hi]=True
                continue
            q=22*r+m
            assert primary[q]==examples[t]
            b,e=marked[q]
            if b>=0:target[t,b:e]=True
        assert int((y<0).sum())==100 and int(target.any(1).sum())==120 and not(target&~valid).any()
        assert set(y.tolist())=={-1,0,1,2}
        result.append((*inputs(x,pack,before,a),y,target,expected))
    assert len(result)==64
    tags["features"]=pin([fingerprint(p)for p in result])
    return result,tags


def update(net,opt,block,j,arm):
    *v,y,labels,past=block
    opt.zero_grad(set_to_none=True)
    active=y.ge(0)
    logits,mass,_=net(*v)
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
    assert cost.isfinite()
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if j==1:
        assert net.receive.weight.grad.abs().sum()==0 and net.send.weight.grad.abs().sum()>0
    if j==2:assert all(p.grad is not None and bool(p.grad.abs().sum())for p in net.parameters())
    opt.step()
    return dict(j=j,cost=float(cost.detach()),norm=float(norm),
          pieces=[float(x.detach())for x in (action,retain,contact,extra)],
          right=int(logits[active].argmax(1).eq(y[active]).sum()),
          prior=int(logits[~active].argmax(1).eq(past[~active].argmax(1)).sum()))


@torch.no_grad()
def measure(net,batches):
    counts=torch.zeros(4,dtype=torch.long)
    for *x,y,mask,past in batches:
        z=net(*x)[0].argmax(1)
        counts+=torch.stack([((y==i)&(z!=i)).sum()for i in (2,0,1)]+[((y<0)&(z!=past.argmax(1))).sum()])
    return counts.tolist()
