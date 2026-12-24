"""FLYLOOP. Read-only comparisons. The transition never receives the target."""
import hashlib
import math
import numpy as np
import torch
import flyloop_cases as c


def seal(*a):
    v=hashlib.sha256()
    for x in a:
        if torch.is_tensor(x):
            x=x.detach().contiguous().cpu().numpy()
        if isinstance(x,np.ndarray):
            x=x.tobytes()
        v.update(x)
    return v.hexdigest()


def splice(model,x,a,b,swap):
    # These times are part of the examiner's intervention only. The normal
    # policy has no exchange logic, known boundaries or pair information.
    n=x.shape[1]
    idx=torch.arange(n)
    chosen=(idx>=n//4)&(idx<n//2)
    pre,states=model.flow(x[:a])
    take=idx ^ ((~chosen).long() if swap else 0)
    mid,states=model.flow(x[a:b],states[-1][take])
    take=idx ^ (chosen.long() if swap else 0)
    post,_=model.flow(x[b:],states[-1][take])
    return torch.cat([pre,mid,post])


def pattern(v):
    # Prefix so a reader cannot interpret zero-padded hexadecimal as an integer.
    return "x"+np.packbits(v,bitorder="little").tobytes().hex()


def angles(u,v):
    dot=(u*v).sum(-1)
    cross=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    return np.degrees(np.arctan2(abs(cross),dot))


def decision(z,w,meta,donor=False):
    # Numerical tests use unrounded values. Angular summaries include responses
    # >=0.5 even if excessive. Quiet samples have no target angle.
    assert np.isfinite(z).all()
    a,b,f,d,end=meta["bounds"]
    magnitude=np.linalg.norm(z,axis=-1)
    power=magnitude>=.5
    okpower=power&(magnitude<=1.5)
    if donor:
        w=w[:,np.arange(w.shape[1])^1].copy()
        w[:a]=w[:a,np.arange(w.shape[1])^1].copy()
        n=w.shape[1]//4
        w[a:f,n:2*n]=w[a:f,n:2*n][:,np.arange(n)^1]
    active=np.linalg.norm(w,axis=-1)>.5
    error=angles(z,w)
    goal=okpower&(error<=15.)
    quiet=magnitude<=.15
    ok=np.where(active,goal,quiet)
    slots=np.array(meta["slot"])
    records=[]
    for j,label in enumerate(c.TASKS):
        n=meta["groups"]*2
        take=slice(n*j,n*(j+1))
        final=ok[-3:,take].all(0)
        pre=ok[d-2:d,take].all(0) if label=="pause" else np.ones(n,bool)
        hit=final&pre
        mask=active[-3:,take]&power[-3:,take]
        err=error[-3:,take][mask]
        # First correct response following the change, with a separate count
        # for no correct response in the allowed interval.
        lo,hi={"hold":(0,end),"cancel":(b,end),"replace":(b,end),"pause":(f,d)}[label]
        meets=ok[lo:hi,take]
        reached=meets.any(0)
        times=meets.argmax(0)[reached]
        ms=meta["clock"][lo:hi,take].cumsum(0)[times,np.where(reached)[0]]
        old_angle=angles(z[b:,take],w[0,take])
        old=(power[b:,take]&(old_angle<=15))
        pen=power[-3:,take]
        obsolete=(old[-3:]&pen).any(0) if label in ("replace","cancel") else np.zeros(n,bool)
        drift=[]
        for k in range(24):
            view=(slots[take]==k)
            focus=mask[:,view]
            columns=error[-3:,take][:,view][focus]
            drift.append([int(view.sum()),int(hit[view].sum()),int(focus.sum()),
                          int(round(columns.sum()*1000))])
        groups=lambda q:q.reshape(-1,2).all(1)
        records.append(dict(task=label, hit=int(hit.sum()), both=int(groups(hit).sum()),
             left=pattern(hit[::2]), right=pattern(hit[1::2]),
             final=int(groups(final).sum()), pause=int(groups(pre).sum()),
             partial=int((~ok[a:-3,take]).any(0).sum()),
             bad_ticks=int((~ok[a:-3,take]).sum()), elapsed=int((end-a-3)*n),
             late=int((~ok[-3:,take]).sum()), guard=int((~quiet[-3:,take]).sum()),
             idle=int((~power[-3:,take]).sum()), excess=int((magnitude[-3:,take]>1.5).sum()),
             heading_count=int(len(err)), mdeg=int(round(err.sum()*1000)),
             intrusion=int(obsolete.sum()), prev_ticks=int(old.sum()) if label in ("replace","cancel") else 0,
             never=int((~reached).sum()), ticks=int(times.sum()), span=int(hi-lo), ms=int(ms.sum()),
             by_angle=drift))
    return records


@torch.no_grad()
def evaluate(model,reverse):
    model.eval()
    stats={}
    tapes={}
    for name in (reversed(c.SCHEDULES) if reverse else c.SCHEDULES):
        x,y,m=c.decks(1,schedule=name)
        a,_,b,_,_=m["bounds"]
        normal,hidden=model.flow(x)
        branch=splice(model,x,a,b,False)
        records={"normal":normal,"swap":splice(model,x,a,b,True),"resume":branch}
        tag=dict(deck=seal(x,y),standard=seal(normal,hidden),ticks=len(x),ms=m["ms"])
        if model.arm=="local":
            records["severed"]=model.flow(x,link="cut")[0]
            records["relabel"]=model.flow(x,link="sham")[0]
        tag["arms"]={}
        m["clock"]=x[...,6].numpy()*20
        for mode,out in records.items():
            tapes[name+"_"+mode]=out.numpy()
            rows=decision(out.double().numpy(),y.double().numpy(),m,mode=="swap")
            delta=(normal-out).abs().max().item()
            tag["arms"][mode]=dict(hash=seal(out),max_delta=delta,rows=rows)
        stats[name]=tag
    return stats,tapes
