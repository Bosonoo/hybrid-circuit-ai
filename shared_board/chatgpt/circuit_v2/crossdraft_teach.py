"""CROSSDRAFT. A guided comparison loss during practice only."""
from pathlib import Path
import sys,math,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_teach import (N,SLOTS,torch,F,u,ctl,recent,answer,serial,parallel,RATE,LOSS,lab,parts_loss)
from workorder_cell import apply_current
from workorder_train import fingerprint
import playroom_cases as q
from playroom_cases import ARMS,c


def packet(i,j,lex,s,device,arm):
    assert arm in ARMS
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0]if req else "Blank."for req in owners])
    info=tuple(z.to(device)for z in seen)
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,marker,arm,branch(rows)if q.extra(j)else None



OPTIONS=("entry","through")
GAIN=.05


def branch(rows):
    """Cross the two replies while preserving both full requests and the preceding turn."""
    starts=[];answers=[]
    for x,y,g,link in rows[2:4]:
        a=link.index(1)
        b=a+link.count(1)
        assert x[a]==2 and link[a:b]==[1]*(b-a) and x[a+1:b+1]==y[a:b]
        assert y[b-1]==3 and all(t>=8 for t in y[a:b-1])
        starts.append(a)
        answers.append(y[a:b])
    f=next(k for k,(s,t)in enumerate(zip(*answers))if s!=t)
    assert f>0 and min(y[f]for y in answers)>=8
    guided=[rows[r+2][0][:start]+[2]+answers[1-r][:-1]for r,start in enumerate(starts)]
    width=(max(map(len,guided))+31)//32*32
    assert width<=384
    return starts,answers,f,guided,width


def paired(real,other,f):
    """Two negative log likelihoods per draft in **request** order."""
    assert len(real)==len(other)==2
    d=[];measures=[]
    for k in range(2):
        own,new=real[k],other[1-k]
        assert own.ndim==1 and own.shape==new.shape and 0<=f<len(own)
        delta=new[f:]-own[f:]
        d.append(torch.stack((delta[0],delta.sum())))
        measures.append(torch.stack((-own[f],-new[f],-own[f:].sum(),-new[f:].sum())))
    margins=torch.stack(d)
    return F.softplus(1.-margins).mean(0),margins,torch.stack(measures)


def compare(net,plan,electrical,sig,m,prior,real,y,identity=False):
    starts,answers,f,guided,width=plan
    sizes=list(map(len,answers))[::-1]
    alt=torch.tensor([v+[0]*(width-len(v))for v in guided],device=y.device)
    labels=torch.tensor(answers[1]+answers[0],device=y.device)
    assert torch.equal(y,torch.tensor(answers[0]+answers[1],device=y.device))
    limits=[slice(a,a+n)for a,n in zip(starts,sizes,strict=True)]
    def repeat(t):
        return torch.cat([t[2+k,1:2].expand(n,*t.shape[2:])for k,n in enumerate(sizes)])
    def extract(t):return torch.cat([t[k,v]for k,v in enumerate(limits)])
    def stripe(k,start,n):
        source=electrical[k+2]
        return F.pad(torch.cat((source[:start],source[start:start+1].expand(n,-1))), (0,0,0,width-start-n))
    power=torch.stack([stripe(r,starts[r],sizes[r])for r in range(2)])
    signals=repeat(sig)
    def run(tokens):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            text,_,points=u.voltage(net.writer,tokens,power)
        features=answer(net,extract(tokens),extract(points),repeat(prior),signals,repeat(m))
        votes=parallel(net.treadle,*features)
        return recent.project(net.relay,votes,extract(text).float(),signals)
    scores=run(alt)
    assert torch.isfinite(scores).all()
    foreign=F.cross_entropy(scores,labels,reduction="none")
    proof={}
    if identity:
        with torch.no_grad():
            mutation=alt.clone()
            for k,a in enumerate(starts):
                assert alt[k,a+1+f]==answers[1-k][f]
                mutation[k,a+1+f]=answers[k][f]
            baseline=scores.split(sizes)
            changed=run(mutation).split(sizes)
            for u0,z in zip(baseline,changed,strict=True):
                assert torch.equal(u0[:f+1],z[:f+1])
                assert not torch.equal(u0[f+1:],z[f+1:])
            proof["prefix_equal"]=True
        real.retain_grad()
        foreign.retain_grad()
    penalty,d,log=paired(real.split(sizes[::-1]),foreign.split(sizes),f)
    assert torch.isfinite(log).all()
    proof.update(fork=f,pair_tokens=int(labels.numel()),counter_ticks=alt.numel(),
                 nonpad=sum(map(len,guided)),pair_hash=c.pin(plan),
                 margins=d.detach().tolist(),likelihoods=log.detach().tolist(),pressure=penalty.detach().tolist())
    return penalty,proof,(real,foreign)


def targets(row,request,j):
    if not q.extra(j):return torch.zeros_like(request,dtype=torch.bool)
    return (row>=2)&(row<=3)&(request==1)


def direct(obj,teach,raw,parts,physical,arm):
    assert arm in ARMS
    main,branch=parts_loss(obj,teach,parts)
    return main,raw.mean(),branch


def step(net,part,opt,data,j,mode):
    with lab.routed(net,"slow"):
        entry=update(net,part,opt,data,j,mode,identity=j==1)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry


def update(net,part,opt,packet,j,mode,identity=False):
    x,(row,t,request,y,g),info,marker,arm,plan=packet
    assert mode in OPTIONS and arm=='aligned' and bool(plan)==q.extra(j)
    for group,best in zip(opt.param_groups,RATE,strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,prior,electrical,enabled,begin=apply_current(net,x,info)
    assert enabled.sum()==len(t)and enabled[row,t].all()and torch.equal(begin[row,t]-1,request)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    raw=original[row,t].float()
    signals=sig[row,request]
    last=x[row,t]
    features=answer(net,last,v[row,t],prior[row,request],signals,m[row,request])
    choice=parallel(net.treadle,*features)
    scores=recent.project(net.relay,choice,raw,signals)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    physical=targets(row,request,j)
    items=direct(obj,teach,F.cross_entropy(raw,y,reduction="none"),parts,physical,arm)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    note=dict(main=float(loss.detach()),charge=0.)
    if plan:
        penalty,proof,graphs=compare(net,plan,electrical,sig,m,prior,obj[physical],y[physical],identity)
        amount=GAIN*penalty[OPTIONS.index(mode)]
        loss=loss+amount
        note.update(proof,charge=float(amount.detach()))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert plan
        for name,h in zip(("paired_grad","opposed_grad"),graphs,strict=True):
            left,right=h.grad.split(list(map(len,plan[1]))[::1 if name=="paired_grad"else -1])
            note[name]=[float(v.norm())for v in (left,right)]
            assert min(note[name])>0.
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.relay,part.inlet))
    evidence={}
    if j in (1,100,110,320,640):
        with torch.no_grad():
            strict=serial(net.treadle,*features)
            exact=recent.project(net.relay,strict,raw,signals)
            evidence=dict(delta=float((choice-strict).abs().max()),
                          different=int((scores.argmax(1)!=exact.argmax(1)).sum()),
                          source_delta=int((choice.argmax(1)!=strict.argmax(1)).sum()))
    if j in (1,640)or 100<=j<=110:
        evidence["gradients"]=fingerprint({name:par.grad for name,par in part.named_parameters()
                                            if par.grad is not None})
    before=[p.detach().clone()for p in part.parameters()]
    opt.step()
    with torch.no_grad():
        note["change"]=float(torch.stack([(b-p).square().sum()for b,p in zip(before,part.parameters(),strict=True)]).sum().sqrt())
        assert math.isfinite(note["change"])and note["change"]>0
    matches=scores.argmax(1)==y
    width=2 if q.extra(j)else 4
    role=(row<width)&(request==1)
    generic=g==0
    cur=generic&role
    rehearsal=generic&(row>=4)
    return dict(ordinary=int(physical.sum()),joint=int(matches[physical].sum()),
           lesson=int(role.sum()),aligned=int(matches[role].sum()),
           plain=int(cur.sum()),written=int(matches[cur].sum()),
           rehearsal=int(rehearsal.sum()),retained=int(matches[rehearsal].sum()),
           j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,**note,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
