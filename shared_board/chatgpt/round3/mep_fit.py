"""R3MEP. Train each family on the same images, counterfactuals and optimizer draws."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_world import (PRACTICE,AT,LENGTH,glyphs,checksum as signature,World,
                       check,sequence,consequences)
from mep_model import Editor,TAGS,CODE,BANK,ROWS,packed,spelling
from gesture_train import OUT,HOME,checksum
import json


def store(path,doc):
    path.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n"
    path.write_text(text,encoding="utf8",newline="\n")

UPDATES=2400
BATCH=32


def size(model):
    return sum(x.numel() for x in model.parameters())


def validate(dev):
    check()
    torch.manual_seed(701371)
    data=World(*(v.to(dev) for v in sequence(517,24)))
    a=torch.from_numpy(glyphs("accept the link from dax to wux.")).to(dev)
    b=torch.from_numpy(glyphs("reject the link from dax to wux.")).to(dev)
    assert not torch.equal(spelling(a),spelling(b)) and not torch.equal(packed(a),packed(b))
    totals=[]
    for family in "CG":
        m=Editor(family).to(dev)
        totals.append(size(m))
        for arm in "DH":
            m.zero_grad()
            loss,_=m(data,arm)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        with torch.no_grad():
            ans,q=m.practice(data.text,data.frames)
            state=m.initial(len(data.text))
            for j in range(LENGTH):
                before=state.clone()
                state,v,_=m.step(state,data.text[:,j],data.frames[:,j])
                if j in AT:
                    assert torch.equal(before,state)
                    assert torch.allclose(v.logits[:,0],ans.logits[:,AT.index(j)],atol=.0001)
            assert state.shape==(len(data.text),ROWS,BANK)
    print("Parameters, distinct opposite words, branches, gradients and serial check",totals)
    assert max(totals)/min(totals)<1.01


def source(seed,dev,variable,n=PRACTICE,steps=UPDATES):
    r=torch.Generator().manual_seed(272717+seed)
    order=torch.randint(n,(steps,BATCH),generator=r)
    data=sequence(seed,n,variable=variable)
    proof=dict(whole=signature(*data,order),observations=signature(*data[1:],order))
    return World(*(v.to(dev) for v in data)),order.to(dev),proof


def fit(tag,dev,dataset,code=CODE):
    seed=int(tag[2:])
    family,arm=tag[:2]
    torch.manual_seed(240257+seed)
    data,order,proof=dataset
    model=Editor(family).to(dev)
    init=checksum(model)
    t0=int(time.time())
    if dev=="cuda":
        torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001,fused=dev=="cuda")
    stats=[]
    curve=[]
    begin=time.perf_counter()
    for i,ix in enumerate(order.unbind(0),1):
        opt.zero_grad(set_to_none=True)
        loss,item=model(data.take(ix),arm)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        stats.append(torch.cat((loss.detach()[None],norm[None],item)))
        if i==1 or i%100==0:
            x=torch.stack(stats)
            assert torch.isfinite(x).all()
            keys=("loss","grad","task","branches","forecast","accuracy")
            summary=dict(zip(keys,x.mean(0).tolist()))
            curve.append(dict(step=i,updates=len(stats),**summary))
            stats=[]
            if i==1 or i%600==0:
                print(tag,i,round(summary["loss"],4),round(summary["accuracy"],4),
                      int(time.time())-t0,flush=True)
    seconds=time.perf_counter()-begin
    peak=torch.cuda.max_memory_allocated() if dev=="cuda" else 0
    trained=checksum(model)
    assert trained!=init and len(order)==sum(z["updates"] for z in curve)
    place=HOME/code
    place.mkdir(exist_ok=True,parents=True)
    torch.save(model.cpu().state_dict(),place/(tag+".pt"))
    store(OUT/code/(tag+"_fit.json"),dict(tag=tag,seed=seed,initial=init,model=trained,practice=proof,
       steps=len(order),examples=len(data.text),batch=BATCH,parameters=size(model),curve=curve,
       started=t0,ended=int(time.time()),seconds=seconds,peak=peak))


def main(code=CODE,tags=TAGS,n=PRACTICE,steps=UPDATES):
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="*",default=[],choices=tags)
    cli.add_argument("--device",default="cuda")
    args=cli.parse_args()
    dev=args.device
    validate(dev)
    cache={}
    for tag in args.jobs:
        key=(int(tag[2:]),tag[1] not in "AB")
        if key not in cache:
            cache.clear()
            cache[key]=source(key[0],dev,key[1],n,steps)
        fit(tag,dev,cache[key],code)


if __name__=="__main__":
    main()
