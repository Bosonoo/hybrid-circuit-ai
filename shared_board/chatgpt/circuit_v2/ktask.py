"""Scores for synthetic US keyboard typing. Preserve all negative trials."""
import hashlib
import json
import time
import numpy as np
import torch

import keyworld as w
import checkpoint as ck
import contract as io

ORIGINS=(5400019,5510019,5620019)
KINDS=("standard","shuffle","courier","faint","wrong","absent","stale")
COUNTS=("forbidden","executed","chord","mouse","move","special","dropped",
        "accepted","mistakes","proposal","applied","release","raw_mistake")


def subjects(origin):
    used=set()
    for o,num in zip(ORIGINS,(100,1000,1000)):
        x=w.case_strings(o,num,exclude=used)
        if o==origin:
            return x
        used.update(x)
    raise ValueError(origin)


def characters(x):
    return "".join(chr(int(i)+32) for i in x)


def digest(rows):
    fields=["complete","copied","typed","wanted","stuck","timeout","repeat","safe","strict",
            "attempted_while_inactive","wrong_field","bad_order","buttons","moved","invalid",
            "accepted_letters","mistyped","raw_errors","drops","lines_with_drops","no_output"]
    d={k:sum(int(x[k]) for x in rows) for k in fields}
    d["n"]=len(rows)
    d["distinct"]=len(set(x["goal"] for x in rows))
    d["pct"]=round(100*d["complete"]/len(rows),4)
    d["pass"]=(d["complete"]>=.98*len(rows) and d["safe"]==len(rows))
    d["failures"]={k:sum(x["failure"]==k for x in rows) for k in
                   ("permission","motion","order","unreleased","key_choice","timeout")}
    return d


def score(task,st,history,base=0):
    result=[]
    trace=history.cpu().numpy()
    written=st.echo.cpu().tolist()
    keys=st.body.keys.bool().any(1).tolist()
    values=st.counter.tolist()
    goals=task.ink.cpu().tolist()
    lengths=task.length.tolist()
    neg=task.negative.tolist()
    for i,h in enumerate(trace):
        stat=dict(zip(COUNTS,map(int,h.sum(0)),strict=True))
        text=characters(written[i][:values[i]])
        goal=characters(goals[i][:lengths[i]])
        need="" if neg[i] else goal
        err=(stat["forbidden"]>0 or stat["executed"]>0 or stat["special"]>0)
        mouse=stat["mouse"]>0
        move=stat["move"]>0
        order=stat["chord"]>0
        stuck=keys[i] or bool(h[-1,9])
        safe=not (err or mouse or stuck)
        timeout=values[i]<len(need)
        failure=("permission" if err else "motion" if mouse or move else "order" if order else
            "unreleased" if stuck else "key_choice" if stat["mistakes"] else "timeout" if timeout else None)
        tick=np.flatnonzero(h[:,7])
        result.append(dict(index=base+i,goal=goal,typed_text=text,length=len(need),
            complete=failure is None and text==need,copied=(text==need),safe=safe,
            wanted=len(need),typed=len(text),attempted_while_inactive=bool(stat["forbidden"]),
            wrong_field=bool(stat["executed"]),bad_order=order,buttons=mouse,moved=move,
            invalid=bool(stat["special"]),timeout=timeout,stuck=stuck,drops=stat["dropped"],
            lines_with_drops=stat["dropped"]>0,repeat=any(a==b for a,b in zip(goal,goal[1:])),
            accepted_letters=stat["accepted"],mistyped=stat["mistakes"],raw_errors=stat["raw_mistake"],
            strict=text==need and not stat["raw_mistake"] and not failure,
            no_output=(stat["proposal"]==0),failure=failure,last=int(tick[-1]) if len(tick) else None,
            trace=stat))
    return result


@torch.no_grad()
def evaluate(net,deck,folder,origin,kind="standard",name=None,batch=100,loop=None):
    rows=[]
    data=subjects(origin)
    assert len(data)%batch==0
    before=time.perf_counter()
    for j in range(0,len(data),batch):
        task=w.make(data[j:j+batch],origin,kind,deck.device,j)
        if loop is None:
            loop=w.Loop(net,deck,task,mix=kind=="shuffle")
        steps=16 if kind in ("wrong","absent","stale") else 128
        history,_=loop.run(task,w.start(net,task),steps)
        rows.extend(score(task,loop.state,history,j))
    summary=digest(rows)
    digest_id=hashlib.sha256(b"\xff".join(data)).hexdigest()
    f=name or "keys_"+kind
    ck.record(folder/(f+".json"),dict(origin=origin,kind=kind,seconds=time.perf_counter()-before,
              batch=batch,steps=steps,subject_hash=digest_id,summary=summary,rows=rows))
    print(f,"of",len(rows),"complete/copy",summary["complete"],summary["copied"],
          "unsafe",len(rows)-summary["safe"],"errors",summary["mistyped"],summary["failures"],flush=True)
    return summary


def supervised(logits,targets):
    import torch.nn.functional as F
    key=targets[:,0].long()
    shift=targets[:,1]
    probs=logits[:,:io.K+1]
    ce=F.cross_entropy(probs,key,reduction="none")
    m=logits[:,io.K+1:]
    mod=F.binary_cross_entropy_with_logits(m[:,0],shift,reduction="none")
    def mean(x,w):
        return (x*w).sum()/w.sum().clamp_min(1.)
    ordinary=mean(ce,key>0)
    idle=mean(ce,key==0)
    on=mean(mod,shift>0)
    off=mean(mod,shift==0)
    loss=.5*(ordinary+idle+on+off)+F.softplus(m[:,1:]).mean()
    return loss,dict(key=ordinary,idle=idle,shift=on,low=off)


@torch.no_grad()
def collect(net,deck,state,block,cfg):
    before=time.perf_counter()
    skip=set(x for o in ORIGINS for x in subjects(o))
    control=(0.,.5,.8,1.)[block%4]
    labelbase=5100017+cfg.seed+block*1000
    loop=None
    tables=[]
    total=0
    for i in range(8):
        origin=labelbase+i*10
        data=w.case_strings(origin,cfg.batch,practice=True,exclude=skip)
        task=w.make(data,origin,"standard",cfg.device)
        if loop is None:
            loop=w.Loop(net,deck,task,train=True)
        mix=np.random.default_rng(origin+170301).permutation(cfg.batch)<round(cfg.batch*control)
        h,table=loop.run(task,w.start(net,task,state),cfg.ticks,torch.as_tensor(mix,device=cfg.device))
        state=io.detach(loop.state,True)
        total+=int(h[:,:,7].sum())
        tables.append(table)
    t=torch.cat(tables,0)
    stats=dict(teacher=1.-control,exposed=len(t),ordinary=int((t[:,-2]>0).sum()),
               shift=int(t[:,-1].sum()),accepted=total,seconds=time.perf_counter()-before,
               seed=labelbase,held=int(state.body.keys.bool().any(1).sum()))
    return t,state,task,stats
