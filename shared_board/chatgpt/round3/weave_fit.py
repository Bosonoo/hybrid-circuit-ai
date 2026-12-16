"""R3FOLIOR. Training labels are the output contacts, unknown or silence."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from weave_cell import Weave as Folio,Potentials,Batch,CODE,TAGS,WIDTH
from folio_words import PRACTICE,SIZE,lesson,ORDINARY,FRESH,text,words
from gesture_train import HOME,OUT,save,checksum
from glyph_words import digest

BATCH=48
UPDATES=4000


def size(net):
    return sum(p.numel() for p in net.parameters())


def check(dev):
    torch.manual_seed(513709)
    plain={tuple(words(text(s,(3,0),"dax"))) for group in ORDINARY for s in group}
    extra={tuple(words(text(s,(3,0),"dax"))) for group in FRESH for s in group}
    assert len(extra)==24 and not plain.intersection(extra)
    batch=Batch(*(x.to(dev) for x in lesson(387,8)))
    sizes=[]
    for arm in WIDTH:
        model=Folio(arm).to(dev)
        model.wire(batch.code)
        sizes.append(size(model))
        error,acc=model(batch)
        error.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        with torch.no_grad():
            state=model.start(8)
            codes=model.encode_photos(batch.pictures)
            vector=model.parse(batch.code,batch.hit,codes)
            expect=model.parallel(vector,codes)
            manual=[]
            for i in range(SIZE):
                piece=Potentials(*(p[:,i:i+1] for p in vector))
                state,next_word=model.stream(state,piece,codes)
                manual.append(next_word)
            assert torch.allclose(torch.cat(manual,1),expect,atol=1.e-4)
    print("sizes, gradients, serial reads and split",sizes,flush=True)
    assert max(sizes)/min(sizes)<1.01


def source(seed,dev):
    data=lesson(seed)
    order=torch.randint(PRACTICE,(UPDATES,BATCH),generator=torch.Generator().manual_seed(612569+seed))
    stamp=digest(*data,order)
    return Batch(*(v.to(dev) for v in data)),order.to(dev),stamp


def fit(tag,dev,examples):
    t0=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(841837+seed)
    model=Folio(tag[:2]).to(dev)
    data,order,stamp=examples
    conduct=model.wire(data.code)
    start=checksum(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0001,fused=dev=="cuda")
    curve=[]
    recent=[]
    for i,j in enumerate(order.unbind(0),1):
        batch=Batch(*(x.index_select(0,j) for x in data))
        loss,acc=model(batch)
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
         practice=stamp,conduct=conduct,examples=PRACTICE,parameters=size(model),initial=start,model=end,curve=curve,
         threshold=float(model.reject.sigmoid()),gain=float(model.gain.clamp(1.,4.).exp()),started=t0,ended=int(time.time())))
    return model.to(dev)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    args=cli.parse_args()
    torch.set_num_threads(1)
    check(args.device)
    by_seed={}
    for tag in args.jobs:
        seed=int(tag[-1])
        if seed not in by_seed:
            by_seed[seed]=source(seed,args.device)
        fit(tag,args.device,by_seed[seed])
