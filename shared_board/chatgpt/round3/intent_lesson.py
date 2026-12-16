"""R3LINKR. Paired practice in word order, refusals and unrelated speech."""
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
from link_lesson import (NAME,PEN,SLOTS,ORDINARY,DRAW,IDENTIFY,TAGS,SIZE,BATCH,
                         encode,similarity,contacts,ROLES,FOCUS,background,
                         vocabulary,inventory,save,size,HOME,OUT,checksum,signature,digest,
                         optics,objective,course as original)
from intent_cell import CODE,Coupling

STEPS=2800
NEG=(
    "Do not draw {}.", "Don't sketch {}.", "I never asked you to draw {}.",
    "Please don't draw {}.", "No picture of {}.", "I do not want a drawing of {}.",
    "Do not show me {}.", "I will sketch {}.", "I drew a picture of {}.",
    "I might draw {}.", "Who is {}?", "Tell me about {}.", "I have a {}.",
    "Is {} nice?", "What about {}?", "Would {} like to play?", "I like {}.",
    "Never draw {}.", "No sketch of {}.", "Don't make a picture of {}.",
    "I had a dream about {}.", "I was thinking of {}.", "Let's talk about {}.",
    "If I draw {} will that help?", "I am drawing {}.", "I will draw {} tomorrow.",
)
WHAT=NAME+(
    "What is this?", "Do you remember this?", "Can you identify this?",
    "The name here, please.", "What is it?", "Name the one here.",
    "Tell me who it is.", "Which one am I looking at?", "Whose name was this?",
    "Who am I pointing at?", "Whose is that?", "Who do I mean?",
    "I am pointing. Tell me the name.", "Name that one, please.",
    "Which one is here?", "How do you call this?", "Does this have a name?",
    "Which one do I mean?", "Any idea who that is?",
)
HOW=PEN+(
    "Paint {}.", "Can you paint {}?", "A drawing of {}.", "Picture of {}.",
    "Can you make a sketch of {}?", "I want you to paint {}.", "Show a picture of {}.",
    "Make a picture of {}.", "Please do a picture of {}.", "Draw me {}.",
    "Paint me a picture of {}.", "Give me a sketch of {}.", "Do {} on paper.",
    "Will you show {}?", "A picture showing {}.", "Sketch {} again.",
    "Put {} on the page.", "Put a picture of {} here.", "Make a sketch of {}.",
    "Could I get a picture of {}?", "Draw a sketch of {}.", "Can I see {}?",
)
BEFORE=("Please","Well","Now","Go on and","First","Then","Next","I think you should",
        "All right","Would you please","Can you","Will you","Could you please","Okay")
AFTER=("if you can","again","here","for me","please","one more time","now","on paper",
       "on the page","for us","right now","today","as well","this time","once")


@lru_cache(maxsize=1)
def known():
    v=inventory()+list(WHAT+BEFORE+AFTER)+[t.format("") for t in HOW+NEG]
    return vocabulary(v)


def vary(r,q):
    if r.random()<.34:
        q=r.choice(BEFORE)+" "+q[0].lower()+q[1:]
    if r.random()<.38:
        q=q[:-1]+" "+r.choice(AFTER)+q[-1]
    return q if len(q)<78 else q[:77]+"."


@lru_cache(maxsize=3)
def course(seed):
    from link_cases import SEE,DO
    r=random.Random(539839+seed)
    result=[]
    for i,rec in enumerate(original(seed)):
        q,act,slots,labels,keys,order,target,pointer=rec
        if act==IDENTIFY:
            q=vary(r,r.choice(WHAT))
            if q in SEE:
                q=r.choice(NAME)
        if act==DRAW:
            # Keep the original absent distortions and their targets.
            # The value from practice is the only unseen word in PEN.
            for t in PEN:
                left,right=t.split("{}")
                if q.startswith(left) and q.endswith(right):
                    inner=q[len(left):len(q)-len(right)]
                    if inner.isalpha():
                        break
            else:
                raise AssertionError("Expected practice word")
            q=vary(r,r.choice(HOW).format(inner))
            if q in [t.format(inner) for t in DO]:
                q=r.choice(PEN).format(inner)
        if act==ORDINARY and i%8 in (0,5):
            q=vary(r,r.choice(NEG).format(r.choice(labels)))
        result.append((q,act,slots,labels,keys,order,target,pointer))
    return result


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
