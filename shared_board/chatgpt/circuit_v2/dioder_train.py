"""DIODER. Learn whether to change and which words to change from later replies."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stay_run import ask
from diode_cell import Contact,words
from diode_train import base,digest,feedback,STEPS,BATCH
from diode_world import lessons,TASKS
from parcel_train import setup,check_temperature
from parcel_world import mark

FIT_PREFIXES=("listener.local.","listener.meter.")


@torch.no_grad()
def missing(net,x,y):
    """Give the unmodified cell all three future questions before the new event."""
    prior,_=net.advance(x[:,:4],net.start(len(x)))
    guessed=ask(net,prior,x[:,5:])
    return (guessed!=y).flatten(1).any(-1)


def open_paths(net):
    net.requires_grad_(False)
    for p in (net.listener.local,net.listener.meter):
        p.requires_grad_(True)
    changed=[v for k,v in net.named_parameters() if v.requires_grad]
    assert all(v.requires_grad==k.startswith(FIT_PREFIXES) for k,v in net.named_parameters())
    return changed


def learn_to_write(net,x,y,needed):
    assert needed.dtype==torch.bool and needed.ndim==1
    # Dynamic credit assignment using the original practice row and future
    # task targets, never its event category. Every branch has the same cost.
    st,_=net.advance(x[:,:5],net.start(len(x)))
    loss=-feedback(net,st,x[:,5:],y)/9.
    return (loss*needed).sum()/needed.sum().clamp(min=1)


def fit(root,form,seed,school,device):
    setup(seed)
    net,origin=base(root,form,seed)
    started=time.monotonic()
    x,y,tasks=school
    n=len(x)
    assert x.shape==(12288,8,14,10)
    needed=torch.cat([missing(net,b,g) for b,g in zip(x.split(BATCH),y.split(BATCH))])
    shown=x[:,4]
    features=torch.cat([words(net,b) for b in shown.split(512)])
    present=shown[...,0]>0
    batches=torch.Generator().manual_seed(400517+seed)
    torch.randperm(n,generator=batches)
    deck=torch.randint(n,(STEPS,BATCH),generator=batches)
    torch.manual_seed(90531+seed)
    gate=Contact()
    init=mark(torch.cat([v.detach().flatten() for v in gate.parameters()]).numpy())
    prev=root/("v2diodeschool"+form.lower()+str(seed))
    past=json.loads((prev/"settings.json").read_bytes())
    assert past["selection"]==mark(deck.numpy()) and past["origin"]==origin
    assert past["source"]==mark(x.numpy()) and past["replies"]==mark(y.numpy())
    assert init==json.loads((prev/"future.json").read_bytes())["start"]
    # Compare the derived training decisions with the oracle for the report.
    oracle=(tasks<3)
    diagnostics=[]
    for i,name in enumerate(TASKS):
        ix=tasks==i
        diagnostics.append(dict(task=name,n=int(ix.sum()),grant=int(needed[ix].sum()),
                           exact=int((needed[ix]==oracle[ix]).sum())))
    net=net.to(device)
    params=open_paths(net)
    cfg=dict(seed=seed,form=form,origin=origin,device=device,start=init,source=past["source"],
             replies=past["replies"],selection=past["selection"],need=mark(needed.numpy()),n=n,
             program=digest(Path(__file__)),indices=list(FIT_PREFIXES),steps=STEPS,batch=BATCH,
             clip=1.,local_lr=.0006,permission_lr=.003,permission=sum(p.numel() for p in gate.parameters()),
             adapted=sum(p.numel() for p in params),whole=sum(p.numel() for p in net.parameters())
                          +sum(p.numel() for p in gate.parameters()))
    d=root/("v2dioderschool"+form.lower()+str(seed))
    d.mkdir()
    with (d/"settings.json").open("x") as fp:
        json.dump(dict(**cfg,evidence=diagnostics),fp,allow_nan=False)
    opt=torch.optim.Adam(gate.parameters(),lr=.003)
    adapt=torch.optim.Adam(params,lr=.0006)
    xx,yy,mask=x.to(device),y.to(device),needed.to(device)
    records=[]
    with (d/"steps.jsonl").open("x") as fp:
        for step,inds in enumerate(deck,1):
            if device=="cuda" and (step==1 or not step%100):
                check_temperature()
            logits=gate(features[inds],present[inds])
            permission=F.binary_cross_entropy_with_logits(logits,needed[inds].float())
            opt.zero_grad(set_to_none=True)
            permission.backward()
            scale=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            batch=inds.to(device)
            cost=learn_to_write(net,xx[batch],yy[batch],mask[batch])
            adapt.zero_grad(set_to_none=True)
            cost.backward()
            energy=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            adapt.step()
            if step in (1,50) or not step%100:
                with torch.no_grad():
                    guess=torch.cat([gate(features[q],present[q]) for q in torch.arange(n).split(512)])>0
                row=dict(step=step,loss=permission.item(),local=cost.item(),norm=float(scale),
                         local_norm=float(energy),fit=int((guess==needed).sum()),correct=int((guess==oracle).sum()),
                         false_allow=int((~oracle&guess).sum()),false_stop=int((oracle&~guess).sum()),
                         seconds=time.monotonic()-started)
                fp.write(json.dumps(row,allow_nan=False)+"\n")
                fp.flush()
                records.append(row)
                if step==1 or not step%300:
                    print(form,seed,step,row["correct"],round(row["local"],7),round(row["seconds"],2),flush=True)
    path=d/"u1200.pt"
    with path.open("xb") as fp:
        torch.save(dict(net=net.cpu().state_dict(),level=gate.state_dict(),config=cfg,steps=STEPS,
                        opt=opt.state_dict(),adapt=adapt.state_dict(),random=torch.random.get_rng_state(),
                        gpu=torch.cuda.get_rng_state() if device=="cuda" else None),fp)
    with (d/"result.new").open("x") as fp:
        json.dump(dict(rows=records,sha=digest(path),elapsed=time.monotonic()-started,
                       exact=sum(v["exact"] for v in diagnostics),program=cfg["program"]),fp,allow_nan=False)
    (d/"result.new").rename(d/"result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    parser.add_argument("--forms",nargs="+",choices=("PD4","GP4"),default=("PD4","GP4"))
    parser.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    a=parser.parse_args()
    for k in a.seeds:
        setup(k)
        data=lessons(k)
        for f in a.forms:
            fit(a.root,f,k,data,a.device)
