"""R3Z. Learn a single firing current and its projections from reply letters."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_current import Contact,Verbatim,assemble,ABC,CHANNELS,POSITIONS,INPUTS,CODE
from topic import size,HOME,OUT,save,checksum
from topic_revision import inventory,words,PEOPLE,ROLES,SEALED
from long_visit import Player,prompt
from topic_test import verify_fit
from topic_revision import STEPS as LESSONS,CODE as PARENT

N=96
W=48
COUNT=1200
BATCH=64
ALPHA="abcdefghijklmnopqrstuvwxyz"


@lru_cache(maxsize=1)
def background():
    # Avoid lexical collisions in the first practice for the spelling pathway.
    return frozenset([t.lower() for row in inventory() for t in words(row)])|frozenset(
        s.lower() for s in PEOPLE+SEALED)


def novel(r,avoid,n):
    for _ in range(5000):
        x="".join(r.choices(ALPHA,k=n))
        if x not in avoid:
            avoid.add(x)
            return x.capitalize()
    raise RuntimeError("Name pool exhausted")


@lru_cache(maxsize=3)
def practice(seed):
    r=random.Random(349583+seed)
    avoid=set(background())
    groups=[]
    for role in ROLES:
        for n in range(3,8):
            names=[novel(r,avoid,n) for _ in range(N)]
            group=[]
            for token in names:
                what=f"{role}'s name is {token}."
                group.append([(f"My {what}","Okay, your "+what),(f"What is my {role}'s name?","Your "+what)])
            groups.append(group)
    r.shuffle(groups)
    return groups


def reserved():
    seen=set(background())
    for seed in range(1,4):
        for group in practice(seed):
            for story in group:
                seen.add(story[0][0].rstrip(".").split()[-1].lower())
    return seen


@torch.no_grad()
def collect(model,groups):
    """Drive actual selected inputs, then teacher characters. No answer
    span or role marker is recorded. All reply letters enter the loss.
    """
    count=len(groups[0])
    dev=model.dev
    player=Player(model,count)
    idx=torch.arange(count,device=dev)
    data=[]
    for history in groups:
        player.reset()
        for j in range(2):
            raw,answer=zip(*(row[j] for row in history),strict=True)
            stimulus,which=model.listen(player.state,idx,raw)
            bank=model.selected_letters(player.state)
            questions=[prompt(x) for x in stimulus]
            correct=[[ABC[c] for c in a+"\n"] for a in answer]
            stream=[x+y for x,y in zip(questions,correct,strict=True)]
            end=[len(a) for a in stream]
            span=max(end)
            assert max(map(len,correct))<=W
            offsets=torch.tensor([len(q)-1 for q in questions],device=dev)
            target=torch.tensor([a+[-1]*(W-len(a)) for a in correct],device=dev)
            inputs=torch.tensor([a+[0]*(span-len(a)) for a in stream],device=dev).T.contiguous()
            features=torch.empty(count,span,INPUTS,device=dev)
            on=torch.empty(count,span,device=dev,dtype=torch.bool)
            outputs=torch.empty(count,span,65,device=dev)
            stopped=[]
            for t,x in enumerate(inputs.unbind(0)):
                player(x)
                feat,active=player.record[-2:]
                features[:,t].copy_(feat)
                on[:,t].copy_(active)
                outputs[:,t].copy_(player.logits)
                if t+1<span and t+1 in end:
                    lanes=idx[torch.tensor([i for i,q in enumerate(end) if q==t+1],device=dev)]
                    stopped.append((lanes,tuple(v.index_select(0,lanes) for v in player.state)))
            # If the learned input had different lengths, ignore padding
            # and continue each lane at the exact end of its answer.
            for lanes,future in stopped:
                for x,y in zip(player.state,future,strict=True):
                    x.index_copy_(0,lanes,y)
            axis=(offsets[:,None]+torch.arange(W,device=dev)).clamp_max(span-1)
            index=idx[:,None],axis
            x=features[index]
            active=on[index] & target.ge(0)
            native=outputs[index].gather(2,target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            data.append((x,active,bank,native,target))
    return tuple(torch.cat(z,0).contiguous() for z in zip(*data,strict=True))


def cost(head,item):
    x,ready,bank,prior,target=item
    taps=head.batch(x,ready,bank)
    m=head.kernel().T.index_select(0,target.clamp_min(0).flatten()).view(*target.shape,CHANNELS)
    p=(taps*m).sum(-1)+(1.-taps.sum(-1)).clamp_min(0.)*prior
    mask=target.ge(0)
    loss=-(p.clamp_min(1.e-13).log()*mask).sum()/mask.sum()
    return loss


@torch.no_grad()
def parity(head,data):
    x,active,bank,_,_=data
    n=len(x)
    prior=x.new_ones(n)
    q=x.new_zeros(n,POSITIONS)
    carry=[]
    for t in range(x.shape[1]):
        prior,q=head.step(prior,q,x[:,t],active[:,t])
        carry.append(q)
    rolled=torch.stack(carry,1)
    out=rolled @ bank
    reference=head.batch(x,active,bank)
    check=(out-reference).abs().max().item()
    assert check<3.e-5 and rolled.sum(-1).max()<=1.0001
    assert prior.min()>=-1.e-6
    return check


def index(values,indices):
    return tuple(x.index_select(0,indices) for x in values)


def digest(tensor):
    return hashlib.blake2b(tensor.detach().cpu().numpy().tobytes(),digest_size=16).hexdigest()


def signature(groups):
    return hashlib.blake2b(json.dumps(groups,separators=(",",":")).encode(),digest_size=16).hexdigest()


def smoke(dev):
    torch.manual_seed(4153)
    sizes=[size(Contact(f)) for f in "CG"]
    assert max(sizes)<min(sizes)*1.01
    for f in "CG":
        from spelling_current import spelling
        from topic import encode,TERM
        a=spelling(encode(["A bcat.","A g.","Another Test."],dev),
                   torch.tensor([1,1,TERM],device=dev))
        assert a[0,:6].argmax(1).tolist()==[1,28,26,45,52,53] and a[0].sum()==6
        assert a[1,:3].argmax(1).tolist()==[6,52,53] and a[2].sum()==0
        h=Contact(f).to(dev)
        x=torch.rand(3,W,INPUTS,device=dev)
        act=torch.ones(3,W,device=dev,dtype=torch.bool)
        batch=(x,act,a,x[...,0],torch.randint(0,65,(3,W),device=dev))
        value=cost(h,batch)
        value.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.parameters())
        parity(h,batch)
        raw=torch.rand(3,65,device=dev).softmax(-1)
        prob=h.output(raw,x.new_full((3,POSITIONS),1./POSITIONS),a)
        assert torch.allclose(prob.sum(-1),x.new_ones(3),atol=1.e-5)
    print("sizes",sizes,"voltage, projection and derivative checks passed",flush=True)


def learn(tag,dev,laptop=False):
    start=int(time.time())
    seed=int(tag[-1])
    verify_fit(seed,PARENT,LESSONS)
    model=assemble(tag,dev,None)
    course=practice(seed)
    data=collect(model,course)
    assert len(data[0])==2*30*N
    assert (data[2].sum(-1)<=1.).all()
    teacher=signature(course)
    sample=torch.Generator(device="cpu").manual_seed(6123+seed)
    batches=torch.randint(len(data[0]),(COUNT,BATCH),generator=sample)
    torch.manual_seed(918371+seed)
    head=Contact(tag[0]).to(dev)
    before=checksum(head)
    opt=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.0001)
    subset=index(data,batches[0,:12].to(dev))
    initial=parity(head,subset)
    curve=[]
    print(tag,"teacher collection",int(time.time())-start,flush=True)
    logs=[]
    for j,row in enumerate(batches.to(dev),1):
        item=index(data,row)
        loss=cost(head,item)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
        opt.step()
        logs.append(torch.stack([loss.detach(),norm]))
        if j%50==0 or j==1:
            a=torch.stack(logs)
            assert torch.isfinite(a).all()
            ce,g=a.mean(0).tolist()
            curve.append(dict(step=j,updates=len(logs),loss=ce,norm=g))
            logs=[]
            if j==1 or j%300==0:
                print(tag,j,round(ce,6),int(time.time())-start,flush=True)
            if laptop:
                from local_cooling import cool
                cool()
    after=checksum(head)
    final=parity(head,subset)
    assert before!=after
    place=HOME/CODE
    place.mkdir(exist_ok=True,parents=True)
    torch.save(head.cpu().state_dict(),place/(tag+".pt"))
    save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,prior=checksum(model.ear),router=checksum(model.router),
         practice=teacher,selection=digest(batches),seed=seed,initial=before,final=after,groups=len(course),
         targets=digest(data[-1]),seen=int((data[-1]>=0).sum()),active=int(data[1].sum()),
         records=len(data[0]),steps=COUNT,batch=BATCH,width=W,parameters=size(head),curve=curve,
         check=[initial,final],started=start,ended=int(time.time())))


def restore(tag,dev):
    module=Contact(tag[0])
    module.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True))
    info=json.loads((OUT/CODE/(tag+"_fit.json")).read_text())
    assert info["final"]==checksum(module)
    return module.to(dev).eval().requires_grad_(False)


def factory(tag,dev,source=None):
    return assemble(tag,dev,restore(tag,dev),source)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--laptop",action="store_true")
    cli.add_argument("tags",nargs="*")
    op=cli.parse_args()
    torch.set_num_threads(1)
    smoke(op.device)
    for tag in op.tags:
        assert tag in {f+s for f in "CG" for s in "123"}
        learn(tag,op.device,op.laptop)
