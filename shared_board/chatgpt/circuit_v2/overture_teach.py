"""OVERTURE. Supervise the first choice between two practice continuations."""
from pathlib import Path
from collections import Counter
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_cases as lesson
import foyer_teach as slow
from playhouse_teach import (torch,F,u,ctl,recent,answer,apply_current,serial,parallel,
                             RATE,LOSS,N)
from stagecall_cases import pin
ARMS=("emphasis","contrast")
WEIGHT=.25
DEPTH=dict.fromkeys(ARMS,12)


def targets(rows,j):
    """Index only response sites. No label or paired index enters the author."""
    pairs=[]
    for left in ((0,2)if j%2 else (0,)):
        x,y=rows[left:left+2]
        # Local slot ids start at zero, last request is always a location.
        turn=x[-1][-1]-1
        assert turn==y[-1][-1]-1 and turn>=1
        a,b=([v for v in z if v[-1]==turn]for z in (x,y))
        k=next(s for s,(u,v)in enumerate(zip(a,b))if u[1]!=v[1])
        assert 20<=k<=32 and a[0][0]==b[0][0]==2
        assert a[:k]==b[:k]and a[k][0]==b[k][0]
        assert a[k][2]==b[k][2]==0 and min(a[k][1],b[k][1])>=8
        here=[]
        for t,vals in enumerate((x,y),start=left):
            offset=sum(len(z)for z in rows[:t])+sum(z[-1]<turn for z in vals)
            assert vals[offset-sum(len(z)for z in rows[:t])+k]==(a,b)[t-left][k]
            here.append(offset+k)
        pairs.append((*here,k))
    return pairs


def indices(packet,j):
    x,(row,t,req,y,g),_,_=packet
    matrix=torch.stack((row,x[row,t],y,g,req),1).tolist()
    rows=[[]for _ in range(2+2*(j%2))]
    for i,*z in matrix:
        if i>=len(rows):break
        rows[i].append(z)
    return targets(rows,j)


def costs(scores,y,pairs):
    """Each pair contributes exactly one term with two opposing correct targets."""
    uv=torch.tensor([q[:2]for q in pairs],device=y.device,dtype=torch.long)
    a,b=uv.unbind(1)
    x,z=y[a],y[b]
    margins=torch.stack((scores[a,x]-scores[a,z],scores[b,z]-scores[b,x]),1)
    ce=F.cross_entropy(scores[uv.flatten()],y[uv.flatten()])
    coupled=F.softplus(-margins.mean(1)).mean()
    return ce,coupled,margins


def measure(entry,base,ce,paired,margins,pairs):
    def scale(x):return round(float(x.detach())*1.e6)
    entry.update(original=scale(base),emphasis=scale(ce),contrast=scale(paired),
       choices=len(pairs),indexes=pin(pairs),wired=int((margins>1.e-5).all(1).sum()),
       orient=scale(margins.mean()),bias=scale((margins[:,0]-margins[:,1]).abs().mean()*.5))
    return entry


def step(net,part,opt,packet,j,arm):
    assert arm in ARMS
    pairs=indices(packet,j)
    with slow.routed(net,"slow"):
        entry=update(net,part,opt,packet,j,arm,pairs)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry


# Same learner and optimisation as playhouse_teach.step. The extra cost touches
# only the training path. Keep the original step and both losses in the receipt.
def update(net,part,opt,packet,j,arm,pairs):
    x,(row,t,request,y,g),info,marker=packet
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
    main=sum(obj[p].mean()for p in parts)/3
    branch=sum(teach[p].mean()for p in parts)/3
    items=(main,F.cross_entropy(raw,y),branch)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    original_loss=loss
    ce,coupled,margin=costs(scores,y,pairs)
    loss=original_loss+WEIGHT*(ce if arm=="emphasis"else .5*(ce+coupled))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if j==1:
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
    opt.step()
    matches=scores.argmax(1)==y
    record=dict(j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
    return measure(record,original_loss,ce,coupled,margin,pairs)


def audit(home,i):
    lex=lesson.Lexicon(home,i)
    coverage=Counter()
    keys=[]
    for j in range(1,641):
        batch,values,n=lesson.training(i,j,lex,lesson.ARMS[1])
        rows=[[list(z)for z in zip(*v,strict=True)if z[1]!=-100]for v in values]
        ids=targets(rows,j)
        seen=[z for r in rows for z in r]
        for h,(a,b,k)in enumerate(ids):
            references=batch[h*2:h*2+2]
            assert references[0][:-2]==references[1][:-2]and references[0][-1]==references[1][-1]
            (x,g),(y,w)=[lex.pieces(q[-2])for q in references]
            assert x[:k]==y[:k] and x[k]!=y[k]
            assert (seen[a][1],seen[b][1])==(x[k],y[k])and lex.legal[x[k]]and lex.legal[y[k]]
            assert seen[a][0]==seen[b][0]==x[k-1]and g[k]==w[k]==0
            coverage[tuple(sorted((x[k],y[k])))]+=1
        keys.append(pin(ids))
    assert len(coverage)==21 and sum(coverage.values())==960
    print(i,pin(keys),len(coverage),max(coverage.values()),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in range(1,4):audit(Path(sys.argv[1]),i)
