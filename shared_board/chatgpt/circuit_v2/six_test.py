"""Six simultaneous facts and opposite updates. Direct character port only."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
from seam import Dock
from thread_memory import PREVIOUS
import thread_world as w
from thread_test import identify,remembered,decoded
from trainer import now


ORIGIN=20751089
FRESH=20771093
PER=8
ROLES=w.ROLES


def panels(fresh=False):
    """48 private histories. No training or previously examined spelling."""
    skip=[x for _,_,group in w.practice()+w.held() for x in group]
    if fresh:
        skip.extend(x for _,_,group in w.examples(ORIGIN,[4],96,skip) for x in group)
    origin=FRESH if fresh else ORIGIN
    pool={role:names for role,size,names in w.examples(origin,[4],96,skip)}
    values=sum(pool.values(),[])
    assert len(set(values))==576 and not set(values)&set(skip+w.spellings())
    rng=random.Random(origin+1)
    for block,changed in enumerate(ROLES):
        start=block*PER
        order=[name for name in ROLES if name!=changed]
        rng.shuffle(order)
        order.insert(block%3,changed)
        assert order.index(changed)<=2
        forms={role:(block+i+int(fresh))%2 for i,role in enumerate(ROLES)}
        # Every role is taught with each clause equally across blocks.
        names={role:pool[role][start:start+PER] for role in ROLES}
        new=pool[changed][48+start:48+start+PER]
        yield dict(block=block,changed=changed,order=order,forms=forms,names=names,new=new)


def fingerprint(cases):
    return hashlib.sha256(json.dumps(cases,sort_keys=True,ensure_ascii=True).encode()).hexdigest()


def copies(st):
    return type(st)(*(torch.cat((x,x),0) for x in st))


def drift(before,after,changed):
    """Assess exact preservation. Return None for DOCK without the studied contacts."""
    if before.lkey.shape[1]==PREVIOUS:
        return [None]*len(before.lkey)
    delta=(remembered(after)-remembered(before)).abs().flatten(2).amax(2)
    index=ROLES.index(changed)
    keep=torch.arange(len(ROLES))!=index
    return [dict(all=float(delta[j].max()),other=float(delta[j,keep].max()),
                 target=float(delta[j,index])) for j in range(len(delta))]


def pair(stmts):
    return list(zip(*stmts,strict=True))[0]


def examine(model,pack):
    n=PER
    changed=pack["changed"]
    names=pack["names"]
    forms=pack["forms"]
    other=pack["new"]
    order=pack["order"]
    dw=release.legacy().dw
    scene,draw=q.picture(next(k for k in dw.PICTURES if q.picture(k)[0][0]==r.PICTURE))
    ball,where=q.ball("left")
    assert draw[1]==r.DRAW
    state,hello=r.turn(model,model.initial(n),q.PREFIX[0])
    told=[]
    for role in order:
        lines=q.tell(names[role],role,forms[role])
        state,said=r.turn(model,state,pair(lines))
        told.append(dict(role=role,requests=lines,answers=said))
    replace=q.tell(other,changed,1-forms[changed],True)
    claims=q.tell(other,changed,1-forms[changed])
    previews=[("Imagine " if j%2==0 else "Suppose ")+"m"+x[1:] for j,(x,_) in enumerate(claims)]
    fixed,uptake=r.turn(model,state,pair(replace))
    preview,comments=r.turn(model,state,previews)
    both=type(state)(*(torch.cat((x,y),0) for x,y in zip(fixed,preview,strict=True)))
    initial=copies(state)
    mark1=drift(initial,both,changed)
    screen,art=r.turn(model,both,scene[0])
    last,cup=r.turn(model,screen,ball[0])
    mark2=drift(initial,last,changed)
    names_after={role:(other if role==changed else names[role])+names[role] for role in ROLES}
    readers={}
    charge=initial.lkey.shape[1]!=PREVIOUS
    for role in ROLES:
        queries=q.question(names_after[role],role,1-forms[role])
        end,replies=r.turn(model,last,pair(queries))
        observed=decoded(last,role) if charge else [None]*2*n
        before=decoded(initial,role) if charge else [None]*2*n
        readers[role]=[dict(name=key,prompt=prompt,wanted=wanted,said=answer,
                 stored=store,initial=orig,drift=gap)
              for key,(prompt,wanted),answer,store,orig,gap in
              zip(names_after[role],queries,replies,observed,before,drift(last,end,changed),strict=True)]
    _,drawing=r.turn(model,last,draw[0])
    _,location=r.turn(model,last,where[0])
    rows=[]
    for j in range(2*n):
        slot=j%n
        rows.append(dict(id=n*pack["block"]+slot,branch="real" if j<n else "imagine",
                 changed=changed,order=order,old=names[changed][slot],new=other[slot],
                 heard=replace[slot][0] if j<n else previews[slot],response=(uptake+comments)[j],
                 confirmation=replace[slot][1] if j<n else None,mark1=mark1[j],mark2=mark2[j],
                 picture=art[j],cup=cup[j],drawing=drawing[j],right_drawing=draw[1],
                 location=location[j],right_location=where[1],
                 questions={role:readers[role][j] for role in ROLES}))
    return dict(hello=hello,told=told,rows=rows)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    then=time.perf_counter()
    if a.method=="dock":
        model,d=assembly.load(a.checkpoint,"cpu")
        assert type(model) is Dock and d["config"]["stage"]=="rehearse_dock"
        meta=parent_check(a.checkpoint,"dock.json")
    else:
        model,meta=identify(a.checkpoint)
        kind=meta["stage"].removeprefix("rehearse_")
        assert a.method==("mean" if kind=="thread" and meta["normalise"] else kind)
    cases=list(panels(a.fresh))
    seed=model.core.seed
    assert meta["seed"]==seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    summary=dict(checkpoint=a.checkpoint,seed=seed,sha256=meta["sha256"],method=a.method,
        parent=meta["sha256"] if a.method=="dock" else meta["source"],device="cpu",
        labels="direct questions",origin=(FRESH if a.fresh else ORIGIN),proof=fingerprint(cases),roles=ROLES,
        os_input=False,updates=0,usd=0.,histories=len(cases)*PER)
    ck.record(folder/"settings.json",dict(**summary,at=now(),sources=ck.source(),cases=cases))
    for block in cases:
        result=examine(model.core,block)
        j=block["block"]
        ck.record(folder/f"six_{j}.json",result)
        print(j,block["changed"],round(time.perf_counter()-then,2),flush=True)
    ck.record(folder/"six.json",dict(**summary,seconds=time.perf_counter()-then))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--method",choices=("dock","mean","trail","trailline"),required=True)
    p.add_argument("--fresh",action="store_true")
    run(p.parse_args())
