"""SWITCHYARD. Identical lessons, initial weights and fitting for each wiring."""
from pathlib import Path
import argparse
from hashlib import sha256
import sys
import time
import io
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from caravan_train import (setup,prior,FAMILIES,order,update,optimizer,UPDATES,FIRST,settings as previous,
                            weights,load,store,count,signature,assign,raw_weights,digest,read,Trip,codes)
from caravanr_cases import training
from switchyard_cell import Track,signals,METHODS,DRIVES,SELF,WIDTH
from switchyard_cases import sign,audit
from frieze_fit import receipt

LOCK="078f332e5bb5c6dcbc118e27d935e979f9611f4e0927f8a3f1d2fd97ef19811c"


def new(seed):
    torch.manual_seed(FIRST+seed)
    return Track()


def settings(family,seed,origin):
    base=previous(family,seed,origin)
    base.update(lock=LOCK,initial=raw_weights(new(seed)),count=count(new(seed)),cells=6,bias=SELF)
    base["code"].update({n:receipt(n) for n in ("switchyard_train","switchyard_cell","switchyard_cases",
                        "caravanr_cases","caravanr_train")})
    return base


@torch.no_grad()
def materials(root,actor,bank,family,seed):
    xs=list(training(seed))
    ids=[]
    h=sha256()
    for d in xs:
        layout=dict(d["layout"],x=30,y=410)
        rgb=Trip(bank,layout,d["face"],d["prompt"]).frame()
        tokens,raw=read(actor,rgb)
        assert np.array_equal(raw,codes(d["prompt"]))
        x=torch.tensor(tokens)
        ids.append(x)
        h.update(x.numpy().tobytes())
    seq=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=4)
    both=[signals(actor,x)[0] for x in seq.split(32)]
    light={k:torch.cat([item[k] for item in both]) for k in DRIVES}
    y=torch.tensor([[d["intent"],d["traveller"],*d["order"]] for d in xs])
    prior_path=root/("v2caravanrfit"+family+str(seed))/"freshserial.json"
    recorded=load(prior_path)["train"]
    meta=dict(course=signature(xs),checksum=h.hexdigest(),examples=len(xs),
              units=sum(map(len,ids)),maximum=max(map(len,ids)))
    assert all(meta[k]==recorded[k] for k in meta)
    assert sha256(light["live"].numpy().tobytes()).hexdigest()==recorded["signal"]
    return light,seq>=8,y,meta


def train(root,model,inputs,seed,style,method,cfg,meta):
    x,valid,y=inputs
    opt=optimizer(model)
    assert raw_weights(model)==cfg["initial"]
    steps=order(seed)
    log=[]
    restarted=[]
    start=time.monotonic()
    for step,q in enumerate(steps,1):
        a=update(model,opt,x,valid,y,q,method)
        slope=float(model.links.weight.grad.norm())
        assert np.isfinite(slope)
        a["link_grad"]=slope
        log.append(dict(step=step,**a))
        if step==100:
            mid=io.BytesIO()
            torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),mid)
            mid.seek(0)
            bank=torch.load(mid,map_location="cpu",weights_only=True)
            twin=new(seed)
            twin.load_state_dict(bank["net"])
            alt=optimizer(twin)
            alt.load_state_dict(bank["opt"])
            torch.set_rng_state(bank["rng"])
        if 100<step<=110:
            b=update(twin,alt,x,valid,y,q,method)
            b["link_grad"]=float(twin.links.weight.grad.norm())
            assert a==b
            assert all(torch.equal(p,t) for p,t in zip(model.parameters(),twin.parameters(),strict=True))
            for l,r in zip(opt.state.values(),alt.state.values(),strict=True):
                assert set(l)==set(r) and all(torch.equal(l[k],r[k]) for k in l)
            restarted.append(step)
    assert len(log)==UPDATES and log[0]["rate_grad"]>0. and log[0]["link_grad"]>0.
    end=time.monotonic()-start
    file=root/(style+method+".f32")
    if file.exists():
        assert digest(file)==raw_weights(model)
    else:
        weights(file,model)
    assert raw_weights(model)==digest(file)
    return dict(settings=signature(cfg),study=style,method=method,train=meta,
        sha=raw_weights(model),restart=restarted,seconds=end,updates=log)


def fit(root,family,seed):
    setup("cpu",FIRST+seed)
    assert sign(audit())==LOCK
    actor,bank,origin=prior(root,family,seed,"live")
    cfg=settings(family,seed,origin)
    path=root/("v2switchyardfit"+family+str(seed))
    path.mkdir(exist_ok=True)
    if not (path/"settings.json").is_file():
        store(path/"settings.json",cfg)
    assert load(path/"settings.json")==cfg
    data=None
    for drive in DRIVES:
        for method in METHODS:
            name=drive+method
            done=path/(name+".json")
            if done.exists():
                doc=load(done)
                assert doc["settings"]==signature(cfg) and doc["sha"]==digest(path/(name+".f32"))
                continue
            if data is None:
                t=time.monotonic()
                light,valid,y,info=materials(root,actor,bank,family,seed)
                info.update(seconds=time.monotonic()-t)
                data=light,valid,y,info
            x=light[drive]
            meta=dict(info,signal=sha256(x.numpy().tobytes()).hexdigest())
            model=new(seed)
            doc=train(path,model,(x,valid,y),seed,drive,method,cfg,meta)
            print(family,seed,name,doc["updates"][-1]["right"],round(doc["seconds"],1),flush=True)
            store(done,doc)
    assert raw_weights(actor.net.net)==origin["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==origin["hash"]


def restore(root,family,i):
    actor,bank,origin=prior(root,family,i,"live")
    path=root/("v2switchyardfit"+family+str(i))
    cfg=settings(family,i,origin)
    assert load(path/"settings.json")==cfg
    nets={}
    proof={}
    for drive in DRIVES:
        for method in METHODS:
            g=new(i)
            key=drive+method
            record=load(path/(key+".json"))
            assert record["settings"]==signature(cfg) and record["restart"]==list(range(101,111))
            assert record["study"]==drive and record["method"]==method
            p=path/(key+".f32")
            assign(p,g)
            assert raw_weights(g)==record["sha"]==digest(p)
            nets[key]=g.eval().requires_grad_(False)
            proof[key]=record["sha"]
    return actor,bank,nets,dict(origin=origin,weights=proof,settings=signature(cfg))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
