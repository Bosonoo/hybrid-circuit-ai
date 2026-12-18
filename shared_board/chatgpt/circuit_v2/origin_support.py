"""An onset projection learned from optional predecessors. Training only.

All paths consume the same measured word-boundary events. The deployed
projection, if qualified, would be exactly the existing Continuation.
"""
from collections import defaultdict
import torch
from local_order import Continuation,sketch,connection,BASIS,BOUND
from fit_local_order import trace,apply


def discover(b,train,c,hidden):
    # Exact equality here refers to practice currents, not tokens or
    # positions supplied by the question generator. The event includes
    # the delimiter. No strings are available to this solve.
    membership=[j for j in (train.label==c).nonzero()[:,0].tolist() if j not in hidden]
    examples=[]
    for i in membership:
        line=b[i,:int(train.length[i])].contiguous().numpy()
        examples.append((i,tuple(row.tobytes() for row in line)))
    lines=set(x for i,x in examples)
    alternatives=defaultdict(set)
    for _,x in examples:
        for k in range(1,len(x)):
            if x[k:] in lines:
                alternatives[x[:k]].add(x[k])
    optional={p for p,targets in alternatives.items() if len(targets)>=2}
    present={x[0] for _,x in examples}
    added={}
    for i,x in examples:
        for k in range(1,len(x)):
            if x[:k] in optional and x[k] not in present:
                added.setdefault(x[k],(i,k))
    return [b[i,k] for i,k in added.values()],dict(
        support=len(lines),prefixes=len(optional),new=len(added),evidence=list(added.values()))


def solve(train,expand=True,omit=()):
    offsets=set(omit)
    b=sketch(train.drive)
    previous=torch.nn.functional.pad(b[:,:-1],(0,0,1,0))
    events=connection(previous,b)
    valid=torch.arange(b.shape[1])[None,:]<train.length[:,None]
    if offsets:
        valid[sorted(offsets)]=False
    model=Continuation().eval()
    records=[]
    for j in range(2):
        samples=events[valid&(train.label[:,None]==j+1)]
        extra,s=discover(b,train,j+1,offsets)
        if expand and extra:
            pad=torch.stack(extra)
            samples=torch.cat((samples,connection(torch.zeros_like(pad),pad)))
        _,sv,v=torch.linalg.svd(samples.double(),full_matrices=False)
        rank=int((sv>1.e-5).sum())
        assert 0<rank<=BASIS
        model.directions[j,:rank].copy_(v[:rank].float())
        records.append(dict(**s,rank=rank,n=len(samples),expanded=expand))
    return model,records


def blocked_rows(project,z):
    event=sketch(z.drive)
    previous=torch.nn.functional.pad(event[:,:-1],(0,0,1,0))
    paired=connection(previous,event)
    gap=project.discrepancy(paired.flatten(0,1)).reshape(len(paired),-1,2)
    limit=torch.arange(gap.shape[1])[None,:]<z.length[:,None]
    return gap,limit


def diagnose(project,z,raw):
    gaps,valid=blocked_rows(project,z)
    scores=apply(raw,trace(project,z))
    for i in ((raw!=scores)&(z.label==raw)).nonzero()[:,0].tolist():
        col=int(raw[i])-1
        trace_i=gaps[i,:,col][valid[i]]
        bad=(trace_i>BOUND).nonzero()[:,0]
        assert len(bad)
        yield dict(index=i,first=int(bad[0]),length=len(trace_i),
                   discrepancies=trace_i.tolist(),direction=col+1)
