"""R3BOUND. Learn when a statement changes either side of one circuit."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_cell import Stance,CODE,TAGS,BANKS,WIDTH
from stance_lessons import (HOLD,lesson,Items,package,LEARN,PRACTICE,digest)
from glyph_words import letters
from glyph_fit import size,checksum,save,HOME,OUT

UPDATES=4400
BATCH=20


def score(read,e):
    goal=letters(e.spoken)
    size=goal.sum(-1)
    p=(goal*read.sound).sum(-1)/size.clamp_min(1)
    spoken=torch.where(e.silent,read.passive,torch.where(size>0,p,read.unknown))
    # An extra receipt distinguishes a held impulse from an ordinary line.
    spoken=torch.where(e.command.eq(HOLD),read.mode[:,HOLD],spoken)
    requested=e.picture.flatten(1).sum(1)
    centre=read.point.gather(1,e.point[:,None].clamp_min(0)).squeeze(1)
    quiet=1.-read.point.sum(-1)-read.paint
    action=torch.where(e.point>=0,centre,torch.where(requested>0,read.paint,quiet))
    error=(e.picture-read.field).square().flatten(1).sum(1)/requested.clamp_min(8)
    penalty=lambda a:-(a.clamp_min(0)+1.e-7).log()
    loss=(penalty(spoken)+penalty(action)+3.*error).mean()
    return loss,((spoken>.6)&(action>.6)&(error<.2)).float().mean()


def objective(model,data):
    # Three consecutive declarations. Each later task is a new branch
    # from the same state. Only word codes and two pixel planes go in.
    n=len(data.ids)
    old=model.start(n)
    losses=[]
    acc=[]
    for t in range(4):
        if t<3:
            batch=Items(*(x[:,t] for x in data))
            prior=old
        else:
            batch=Items(*(x[:,3:].flatten(0,1) for x in data))
            prior=old[:,None].expand(-1,LEARN-3,-1,-1).reshape(-1,BANKS,WIDTH)
        old,read=model(prior,batch.ids,batch.rgb)
        z,a=score(read,batch)
        losses.append(z)
        acc.append(a)
    return torch.stack(losses[:3]).mean()+2.*losses[3],torch.stack(acc).mean()


def size(net):
    return sum(p.numel() for p in net.parameters())


def check(dev):
    torch.manual_seed(6073)
    sizes=[]
    batch=Items(*(q.to(dev) for q in package(*lesson(3241,5))))
    for f in "CG":
        model=Stance(f).to(dev)
        sizes.append(size(model))
        for separate in (True,False):
            model.separate=separate
            model.zero_grad(set_to_none=True)
            error,_=objective(model,batch)
            error.backward()
            assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
        old=model.start(5)
        buf,record=model(old,batch.ids[:,0],batch.rgb[:,0],sharp=True)
        assert buf.shape==(5,6,1024)
        assert buf.isfinite().all() and buf.min()>=0 and buf.max()<=1
    assert abs(sizes[0]/sizes[1]-1)<.01
    print("sizes and derivatives",sizes,flush=True)


def source(seed,dev):
    histories,pictures=lesson(seed)
    groups=[]
    for i in range(0,PRACTICE,192):
        values=package(histories[i:i+192],pictures[i:i+192])
        groups.append(Items(*(v.to(dev) for v in values)))
    tensors=Items(*(torch.cat(x,0) for x in zip(*groups,strict=True)))
    order=torch.randint(PRACTICE,(UPDATES,BATCH),generator=torch.Generator().manual_seed(527617+seed))
    stamp=digest(*tensors,order)
    return tensors,order.to(dev),stamp


def fit(tag,dev,examples):
    t0=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(841837+seed)
    model=Stance(tag[0],tag[1]=='I').to(dev)
    start=checksum(model)
    data,order,stamp=examples
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0001,fused=dev=="cuda")
    curve=[]
    recent=[]
    for i,j in enumerate(order.unbind(0),1):
        batch=Items(*(x.index_select(0,j) for x in data))
        loss,acc=objective(model,batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        rate=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        recent.append(torch.stack([loss.detach(),acc,rate]))
        if i==1 or i%100==0:
            stats=torch.stack(recent)
            assert torch.isfinite(stats).all()
            a,b,c=stats.mean(0).tolist()
            curve.append(dict(step=i,count=len(recent),loss=a,soft=b,grad=c))
            recent=[]
            if i==1 or i%500==0:
                print(tag,i,round(a,5),round(b,5),int(time.time())-t0,flush=True)
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    model=model.cpu().eval().requires_grad_(False)
    end=checksum(model)
    assert start!=end and sum(x["count"] for x in curve)==UPDATES
    torch.save(model.state_dict(),folder/(tag+".pt"))
    save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=seed,steps=UPDATES,batch=BATCH,
         practice=stamp,examples=PRACTICE,parameters=size(model),initial=start,model=end,curve=curve,
         threshold=model.threshold.sigmoid().tolist(),gain=model.gain.exp().tolist(),
         focus=model.focus.tanh().tolist(),started=t0,ended=int(time.time())))
    return model.to(dev)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    args=cli.parse_args()
    torch.set_num_threads(1)
    check(args.device)
    for tag in args.jobs:
        fit(tag,args.device,source(int(tag[-1]),args.device))
