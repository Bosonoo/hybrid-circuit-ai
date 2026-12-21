"""CITATION. The reader is identical at inference. A trainer observes its sources."""
from collections import Counter
from pathlib import Path
import argparse
import time
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from citation_cases import locked
from wholeword_train import (atomic,weights,digest,signature,store,
            config as parent_config,directory as baseline,read,build,order,restore,
            restart,raw_weights,teach as ordinary,VARIANTS,MODELS,SEAL,STEPS_FIT,BATCH,
            lessons,definitions,open_body,proof)
from wholeword_cell import TURNS,ROWS,VALUE,STEPS,CHANNELS

BLIND="15a0ca16622691b4519cdb5896216508ab960d170a25909e006f668c60932e3e"
SOURCE=.25
EPS=.00002
SMALL=1.e-12


def cases(root):
    prior,practice,base=definitions(root)
    hidden,lock=locked(prior,practice)
    assert lock["code"]==BLIND and signature(base)==SEAL
    return hidden,prior,practice,lock,base


def directory(root,arm,i):
    return root/("v2citation"+arm+str(i))


def config(arm,i,support,state):
    cfg=parent_config(arm,i,support,state)
    return dict(cfg,parent=signature(cfg),credit=SOURCE,tolerance=EPS,floor=SMALL,blind=BLIND,
                align={k:digest(Path(__file__).with_name(k+".py")) for k in
                         ("citation_cases","citation_fit")})


def deposits(actor,x,terms):
    # Use the ordinary forward pass. Neither labels nor a source address
    # may enter it. Recording these tensors does not change the state.
    scores=terms["write"]-3.
    opening=terms["permit"].unsqueeze(-2)
    if actor.variant=="local":
        scores=scores+opening
    scores=scores.masked_fill(~x.mask[...,None],-torch.inf)
    amount=F.pad(scores,(0,0,1,0)).softmax(2)[:,:,1:]
    if actor.variant=="protect":
        amount=amount*opening.sigmoid()
    return amount,(1.-amount.sum(2)).clamp(0.,1.)


def observe(actor,x):
    terms={}
    def log(name):
        def hook(module,arguments,out):
            assert name not in terms
            terms[name]=out
        return hook
    handle=[getattr(actor,k).register_forward_hook(log(k)) for k in ("write","permit")]
    try:
        result=actor(x)
    finally:
        for f in handle:
            f.remove()
    part,hold=deposits(actor,x,terms)
    return result,part,hold


def attribution(actor,x,expected,reply,amount,survive):
    # The alignment is a training-only label. Credit is shared between
    # every site with exactly the spelling, including the end contact.
    signs=actor.alphabet[expected]*expected.ne(0)[...,None]
    match=torch.zeros_like(x.mask)
    matches=(signs.flatten(1)[x.sample]==x.features[:,-VALUE:]).all(1)
    match[x.sample,x.turn,x.place]=matches
    match[:,-1]=False
    assert torch.equal(match.any((1,2)),expected.ne(0).any(1))
    current=amount.new_zeros(len(expected),ROWS)
    for j in range(TURNS):
        credited=(amount[:,j]*match[:,j,:,None]).sum(1)
        current=current*survive[:,j]+credited
    strength=(current*reply.address).sum(-1)
    with torch.no_grad():
        # Reconstruct the whole read including distractors, the question
        # and every signed contact. Check training against live behaviour.
        factors=reply.address.detach().double()
        check=torch.zeros(len(expected),VALUE,dtype=torch.float64)
        for j in reversed(range(TURNS)):
            alpha=(amount[:,j].double()*factors[:,None,:]).sum(-1)
            take=x.turn==j
            selected=x.sample[take]
            check.index_add_(0,selected,alpha[selected,x.place[take],None]*x.features[take,-VALUE:].double())
            factors=factors*survive[:,j]
        diff=float((check-reply.active.flatten(1)).abs().max())
        assert diff<=EPS and float(strength.max())<=1.+EPS and float(strength.min())>=0
    return strength,diff,match


def teach(actor,data,rows):
    x,y=data.get(rows)
    reply,amount,survive=observe(actor,x)
    strength,drift,match=attribution(actor,x,y,reply,amount,survive)
    g=reply.gate
    use=y>0
    recall=use.any(1)
    signs=actor.alphabet[y]
    active=F.softplus(-6.*signs*reply.active).mean(-1)
    penalty=(active*use).sum()/use.sum().clamp_min(1)
    gate=F.binary_cross_entropy_with_logits(g,recall.float())
    extra=-(strength.clamp_min(SMALL).log()*recall).sum()/recall.sum().clamp_min(1)
    joint=penalty+gate+SOURCE*extra
    with torch.no_grad():
        ok=((signs*reply.active>0.).all(-1)|~use).all(-1)&recall
        metric=dict(spell=float(penalty),switch=float(gate),base=float(penalty+gate),
             correct=int(ok.sum()),speak=int(((g>=0.)==recall).sum()),requested=int(recall.sum()),
             credit=float(extra),strong=int((strength>.5).sum()),extreme=int(((strength<SMALL)&recall).sum()),
             target_sites=int(match.sum()),drift=drift)
    return joint,metric


def update(net,opt,data,rows,j):
    opt.zero_grad(set_to_none=True)
    val,measure=teach(net,data,rows)
    assert torch.isfinite(val)
    val.backward()
    assert all(x.grad is not None for x in net.parameters())
    size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    audit={}
    if j in (1,100,110,STEPS_FIT):
        audit={k:float(x.grad.norm()) for k,x in net.named_parameters()}
        if j==1:
            assert all(v>0 for v in audit.values())
    opt.step()
    return dict(step=j,loss=float(val.detach()),norm=float(size),weights=raw_weights(net),**measure,audit=audit)


def train(folder,data,cfg,mode,i):
    p=folder/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return restore(folder,mode,i,cfg)[1]
    start=time.monotonic()
    ids=signature(dict(course=signature(cfg),mode=mode))
    schedule=order(i)
    assert proof(schedule)==cfg["order"]
    net,opt=build(mode,i)
    assert raw_weights(net)==cfg["origin"]
    checkpoint=p/"save100.pt"
    rows=[]
    for j in range(1,111):
        r=update(net,opt,data,schedule[j-1],j)
        rows.append(r)
        if j==100 and not checkpoint.exists():
            save=dict(meta=ids,step=j,net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state())
            atomic(checkpoint,lambda f:torch.save(save,f))
    body,learn=restart(checkpoint,mode,i,ids)
    assert raw_weights(body)==rows[99]["weights"]
    for j in range(101,111):
        assert update(body,learn,data,schedule[j-1],j)==rows[j-1]
    assert raw_weights(body)==raw_weights(net)
    print(mode,i,"replayed",round(time.monotonic()-start,3),flush=True)
    for j in range(111,STEPS_FIT+1):
        r=update(body,learn,data,schedule[j-1],j)
        rows.append(r)
        if j%512==0:
            print(mode,i,j,round(r["loss"],5),r["correct"],r["requested"],round(time.monotonic()-start,2),
                  flush=True)
    trace=p/"training.json"
    if not trace.exists():
        store(trace,rows)
    assert read(trace)==rows
    final=p/"parameters.f32"
    if not final.exists():
        weights(final,body)
    assert digest(final)==raw_weights(body)==rows[-1]["weights"]
    store(p/"result.json",dict(settings=ids,weights=digest(final),trace=digest(trace),
          original=rows[99]["weights"],save=digest(checkpoint),ten=signature(rows[100:110]),
          through=110,count=len(rows),seconds=time.monotonic()-start))
    return restore(folder,mode,i,cfg)[1]


def fit(root,arm,i):
    folder=directory(root,arm,i)
    folder.mkdir(exist_ok=True)
    support_folder=baseline(root,arm,i)
    reader,port,support=open_body(root,arm,i)
    old=sum(t.numel() for fields in reader.net.initial(1) for t in fields)
    cfg=config(arm,i,support,old)
    parent=read(support_folder/"settings.json")
    assert signature(parent)==cfg["parent"] and parent==parent_config(arm,i,support,old)
    settings=folder/"settings.json"
    if not settings.is_file():
        store(settings,cfg)
    assert read(settings)==cfg
    if all((folder/m/"result.json").is_file() for m in VARIANTS):
        for mode in VARIANTS:
            restore(folder,mode,i,cfg)
        return
    _,_,course,lock,earlier=cases(root)
    start=time.monotonic()
    data,sense=lessons(reader,port,course)
    spent=time.monotonic()-start
    assert raw_weights(reader.net)==support["sha256"]
    assert read(support_folder/"practice.json")["sense"]==sense
    sample=order(i)[0]
    checked={}
    for name in VARIANTS:
        model,_=build(name,i)
        assert raw_weights(model)==cfg["origin"]
        ref=read(support_folder/name/"training.json")[0]
        with torch.no_grad():
            loss0,base=ordinary(model,data,sample)
            loss1,measured=teach(model,data,sample)
        assert measured["base"]==ref["loss"]==float(loss0)
        assert all(measured[k]==v==ref[k] for k,v in base.items())
        checked[name]=dict(first=signature(ref),total=float(loss1),**measured)
    audit=folder/"practice.json"
    if not audit.exists():
        store(audit,dict(setup=signature(cfg),sense=sense,seconds=spent,lock=lock,
                 reference=signature(earlier),checked=checked))
    assert read(audit)["sense"]==sense and read(audit)["checked"]==checked
    print(arm,i,"matched",sense["words"],sense["body_contacts"],"seconds",round(spent,3),flush=True)
    for mode in VARIANTS[::1 if i%2 else -1]:
        train(folder,data,cfg,mode,i)
    assert proof(data.values)==sense["tape"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("body",choices=MODELS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    v=p.parse_args()
    fit(v.root,v.body,v.seed)
