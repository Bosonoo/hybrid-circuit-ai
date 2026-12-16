"""R3LINK. Train a small combination of current gains and an action decision.

The interface lesson supplies example contact values. Only actual state
from the single combined model is available at test time.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_cell import (Coupling,CODE,ORDINARY,IDENTIFY,DRAW,contacts,similarity,encode,SLOTS)
from spelling_train import novel,ROLES,reserved,signature,digest
from topic_revision import vocabulary,inventory,background,FOCUS
from topic import size,HOME,OUT,save,checksum
from ink_world import practice as motor_examples

NAME=(
    "Who is this?", "Who is that?", "Name this.", "What is this called?",
    "What do you call this?", "What is the name of this one?", "Name the one I am showing.",
    "Do you know this one?", "Tell me this one's name.", "Can you name this?",
    "Who is the one here?", "Remind me who this is.", "What is that one's name?",
    "What do I call that?", "Tell me which one this is.", "What is this one's name?",
)
PEN=(
    "Draw {}.", "Please draw {}.", "Can you draw {}?", "Draw {} from memory.",
    "Sketch {}.", "Please sketch {}.", "Show me {}.", "Can you sketch {}?",
    "I want a picture of {}.", "Draw a picture of {}.", "Will you draw {}?",
    "Sketch a picture of {}.", "Could you show me {}?", "Make a drawing of {}.",
    "Draw {} again.", "Do a sketch of {}.", "Show {} on paper.",
)
SIZE=4096
STEPS=2000
BATCH=64
TAGS=tuple(f+s for s in "123" for f in "CG")


@lru_cache(maxsize=1)
def known():
    return vocabulary(inventory()+list(NAME)+[t.format("") for t in PEN])


@lru_cache(maxsize=3)
def course(seed):
    r=random.Random(853095+seed)
    seen=reserved()
    avoid=set(seen)
    lessons=[]
    for i in range(SIZE):
        t=i%4
        slots=r.sample(range(SLOTS-1),3)
        labels=[novel(r,avoid,r.randint(3,7)) for _ in slots]
        picked=r.randrange(3)
        absent=r.random()<.30
        if t<2:
            act=ORDINARY
            z=r.random()
            role=r.choice(ROLES)
            if z<.32:
                q=r.choice(background())
            elif z<.54:
                verb=r.choice(["My ","Actually, my "])
                q=verb+f"{role}'s name is {labels[picked]}."
            elif z<.72:
                q=f"What is my {role}'s name?"
            elif z<.84:
                q=r.choice(FOCUS)
            else:
                q=r.choice(("Draw my picture.","Please draw my picture.","Draw a big line going up.",
                            "What is my picture?","Make it tiny.","What is my dog called?"))
        elif t==2:
            act=IDENTIFY
            q=r.choice(NAME)
        else:
            act=DRAW
            token=labels[picked]
            if absent:
                if r.getrandbits(1):
                    j=r.randrange(1,len(token))
                    token=token[:j]+r.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c!=token[j]])+token[j+1:]
                else:
                    token=novel(r,avoid,r.randint(3,7))
            q=r.choice(PEN).format(token if r.getrandbits(1) else token.lower())
        keys=r.sample(range(128),10)
        order=[]
        # For each admission and question, position and distracting
        # pictures vary independently. No target position is passed.
        for j in range(4):
            item=keys[j] if j<3 or absent else keys[picked]
            if j==3 and not absent:
                others=[v for v in keys[:3] if v!=item]
            else:
                others=r.sample(keys[4:],2)
            order.append(r.sample([item,*others],3))
        target=SLOTS if absent else slots[picked]
        pointer=(act==IDENTIFY or (act==ORDINARY and r.random()<.3))
        lessons.append((q,act,slots,labels,keys,order,target,pointer))
    return lessons


def reserved_link():
    names=reserved()
    for s in range(1,4):
        for _,_,_,labels,*_ in course(s):
            names.update(x.lower() for x in labels)
    return names


def optics(seed):
    raw=motor_examples(563713+seed,128).photo.flatten(1)
    # Use an orthonormal basis for this finite practice set to preserve
    # all image inner products. At inference use all 4,608 coordinates.
    basis=torch.linalg.qr(raw.T,mode="reduced").Q
    compact=raw @ basis
    gap=((compact @ compact.T)-(raw @ raw.T)).abs().max()
    assert gap<1.e-3
    return compact,float(gap)


def items(seed,model):
    seq=course(seed)
    source,gap=optics(seed)
    data=[]
    for start in range(0,len(seq),128):
        group=seq[start:start+128]
        n=len(group)
        i=torch.arange(n)
        line,act,slots,labels,keys,order,target,pointer=zip(*group,strict=True)
        loc,keys,screens,goal,verb=map(torch.tensor,(slots,keys,order,target,act))
        ids=encode(line,"cpu")
        r=torch.zeros(n,SLOTS,14,54)
        lexical=contacts(encode([v for row in labels for v in row],"cpu"))
        r[i[:,None],loc]=lexical[:,0].reshape(n,3,14,54)
        name=similarity(ids,r)
        # Construct only visible flashes. Which picture bears a flash
        # is never given as a supervision target.
        flash=torch.zeros(n,4,3)
        flash[:,:3]=(screens[:,:3]==keys[:,:3,None]).float()
        qindex=torch.tensor([v[4][3] if v[6]==SLOTS else v[4][v[2].index(v[6])] for v in group])
        flash[:,3]=(screens[:,3]==qindex[:,None]).float()*torch.tensor(pointer)[:,None]
        assert (flash[:,:3].sum(-1)==1).all()
        assert torch.equal(flash[:,3].sum(-1),torch.tensor(pointer).float())
        visible=flash[:,3].amax(-1,keepdim=True)
        a,b,c=model.exposure(ids,name,visible)
        picture=source.index_select(0,qindex)
        packet=(a,b,c,name,screens,flash,loc,picture,verb,goal)
        data.append(packet)
    return tuple(torch.cat(q,0) for q in zip(*data,strict=True)),source,gap


def objective(model,pack,basis):
    a,b,x,sound,screen,flash,loc,truth,verb,goal=pack
    n=len(a)
    m=torch.arange(n,device=a.device)
    command=model.mode(a,b,x)
    stimuli=basis[screen]
    emitter=model.eye(stimuli,flash)
    bank=basis.new_zeros(n,SLOTS,basis.shape[-1])
    bank[m[:,None],loc]=emitter[:,:3]
    picked=model.compare(emitter[:,3],bank,sound)
    trial=picked[m,(verb-1).clamp_min(0)]
    photo=bank[m,goal.clamp_max(SLOTS-1)]
    observed=(verb==DRAW)&goal.ne(SLOTS)
    grade=(photo-truth).square().sum(1)/truth.square().sum(1).clamp_min(.01)
    first=F.cross_entropy(command,verb)
    second=F.cross_entropy(trial,goal,reduction="none")
    # Identity supervision is deliberately stronger than a bare string
    # loss. Its target is the contact carrying that answer, or null.
    cost=first+(second*(verb!=ORDINARY)).sum()/verb.ne(ORDINARY).sum().clamp_min(1)
    cost=cost+(grade*observed).sum()/observed.sum().clamp_min(1)
    right=(command.argmax(-1)==verb)&((verb==ORDINARY)|(trial.argmax(-1)==goal))
    return cost,right.float().mean()


def restore(tag,dev):
    record=json.loads((OUT/CODE/(tag+"_fit.json")).read_text())
    params=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)
    m=Coupling(tag[0],params["known"].clone())
    m.load_state_dict(params)
    assert checksum(m)==record["final"]
    return m.to(dev).eval().requires_grad_(False)


def fit(seed,dev):
    begin=int(time.time())
    data,basis,gap=items(seed,Coupling("C",known()))
    perms=torch.randint(SIZE,(STEPS,BATCH),generator=torch.Generator().manual_seed(71617+seed))
    names=signature(course(seed))
    stamp=signature([digest(x) for x in data]+[digest(basis)])
    order=digest(perms)
    perms=perms.to(dev)
    mat=basis.to(dev)
    data=tuple(v.to(dev) for v in data)
    for fam in "CG":
        tag=fam+str(seed)
        torch.manual_seed(860743+seed)
        net=Coupling(fam,known()).to(dev)
        pre=checksum(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
        rows=[]
        scores=[]
        start=int(time.time())
        for step,j in enumerate(perms.unbind(0),1):
            sample=tuple(p.index_select(0,j) for p in data)
            loss,ok=objective(net,sample,mat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            scores.append(torch.stack((loss.detach(),ok,norm)))
            if step==1 or step%100==0:
                values=torch.stack(scores)
                assert torch.isfinite(values).all()
                ce,acc,g=values.mean(0).tolist()
                rows.append(dict(updates=len(scores),step=step,loss=ce,joint=acc,norm=g))
                scores=[]
                if step%500==0:
                    print(tag,step,round(ce,6),round(acc,5),int(time.time())-start,flush=True)
        end=checksum(net)
        assert pre!=end
        folder=HOME/CODE
        folder.mkdir(parents=True,exist_ok=True)
        torch.save(net.cpu().state_dict(),folder/(tag+".pt"))
        save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=seed,started=start,prepared=begin,
                ended=int(time.time()),initial=pre,final=end,streams=names,practice=stamp,
                draw=order,steps=STEPS,records=SIZE,parameters=size(net),width=len(known())-1,
                batch=BATCH,projection_difference=gap,curve=rows,
                threshold=net.tonic.detach().sigmoid().tolist(),gain=net.log_gain.detach().exp().tolist(),
                light=float(net.glow.detach().exp())))


def smoke():
    torch.manual_seed(17581)
    counts=[size(Coupling(fam,known())) for fam in "CG"]
    assert max(counts)<1.01*min(counts)
    for f in "CG":
        model=Coupling(f,known())
        cards=torch.rand(5,3,3,48,48)
        cells=torch.rand(5,8,2,48,48)
        ids=encode(["My dog's name is Lina."]*5,"cpu")
        bank=contacts(ids)[:,:SLOTS]
        match=similarity(ids,bank)
        assert torch.allclose(match[:,0,0],torch.ones(5))
        mode,index,other,picture,flash,cmd,votes=model.sense(ids,cards,cells,bank)
        assert picture.shape==(5,2,48,48) and votes.shape==(5,2,9)
        assert mode.shape==index.shape==other.shape==(5,)
        (picture.sum()+votes.sum()+cmd.sum()).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("link addition sizes",counts,"vocabulary",len(known())-1,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--seeds",type=int,nargs="+",default=[])
    opts=cli.parse_args()
    torch.set_num_threads(1)
    smoke()
    for s in opts.seeds:
        assert 1<=s<=3
        fit(s,opts.device)
