"""Train and export the visual strip projection and the fixed role coefficients."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_route import Routed as Parcel
from parcel_train import setup,check_temperature
from envelope_world import ALPHA,BAND,SPEC,practice
from visitkeys import FIXTURE


UPDATES=1600
BATCH=48


from envelope_train import Movie


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export(state,path):
    with path.open("xb") as f:
        np.savez(f,**{k:x.detach().cpu().numpy() for k,x in state.items()})
    return digest(path)


def optical(root,seed,device):
    setup(536700+seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    base=root/"v2envelopeschool"
    receipt=json.loads((base/"receipt.json").read_text())
    assert receipt["fixture"]==FIXTURE and digest(base/"school.npz")==receipt["array"]
    with np.load(base/"school.npz",allow_pickle=False) as z:
        paper=torch.tensor(z["paper"],device=device)
        truth=torch.tensor(z["onsets"],device=device)
    new=root/"v2holdschool"
    evidence=json.loads((new/"receipt.json").read_bytes())
    assert evidence["fixture"]==FIXTURE and digest(new/"extra.npz")==evidence["array"]
    levels=torch.tensor([z[-1] for z in SPEC],device=device,dtype=torch.float32).repeat(len(paper)//3)
    with np.load(new/"extra.npz",allow_pickle=False) as z:
        paper=torch.cat([paper,torch.tensor(z["ink"],device=device)])
        truth=torch.cat([truth,torch.tensor(z["target"],device=device)])
        mode_x=torch.tensor(z["signals"],device=device)
        mode_y=torch.tensor(z["mode"],device=device)
    levels=torch.cat((levels,torch.tensor([243.,255.],device=device).repeat(1024)))
    assert len(levels)==len(paper)==len(truth)
    d=root/("v2holdeye"+str(seed))
    d.mkdir()
    sheet=Movie().to(device)
    prior=torch.ones(len(ALPHA)+1,device=device)
    prior[0]=.18
    opt=torch.optim.Adam(sheet.parameters(),lr=.002)
    settings=dict(seed=seed,n=UPDATES,rate=.002,batch=BATCH,optimizer="Adam",clip=1.,
                  device=device,classes=len(prior),blank=.18,roi=[40,BAND],extra=evidence['array'],mode_steps=400,
                  params=sum(q.numel() for q in sheet.parameters()),training=receipt["array"],
                  programs={name:digest(Path(__file__).with_name(name+".py"))
                            for name in ("hold_train","hold_world","envelope_train","hold_light")})
    with (d/"settings.json").open("x") as out:
        json.dump(settings,out)
    rows=[]
    start=time.perf_counter()
    for i in range(1,UPDATES+1):
        ids=torch.randint(len(paper),(BATCH,),device=device)
        background=levels[ids,None,None]
        x=(background-paper[ids])/(background-47.)
        y=truth[ids].long()
        opt.zero_grad(set_to_none=True)
        z=sheet(x)
        loss=F.cross_entropy(z.transpose(1,2).reshape(-1,len(prior)),y.reshape(-1),weight=prior)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(sheet.parameters(),1.)
        opt.step()
        if i==1 or i%100==0:
            with torch.no_grad():
                heat=check_temperature() if device=="cuda" else 0
                err=(z.argmax(1)!=y).float().mean()
                row=dict(step=i,loss=float(loss.detach()),gradient=float(norm),column_error=float(err),
                         elapsed=time.perf_counter()-start,temperature=heat)
                assert math.isfinite(row["gradient"]) and math.isfinite(row["loss"])
                rows.append(row)
                print(seed,i,round(row["loss"],5),round(row["column_error"],5),heat,flush=True)
        if i in (800,1600):
            with (d/("train"+str(i)+".pt")).open("xb") as out:
                torch.save(dict(net=sheet.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),
                                gpu=torch.cuda.get_rng_state() if device=="cuda" else None,rows=rows),out)
    gate=nn.Linear(mode_x.size(1),3).to(device)
    ctl=torch.optim.Adam(gate.parameters(),lr=.002)
    levels_trace=[]
    for i in range(1,401):
        ids=torch.randint(len(mode_x),(BATCH,),device=device)
        ctl.zero_grad(set_to_none=True)
        loss=F.cross_entropy(gate(mode_x[ids]),mode_y[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(gate.parameters(),1.)
        ctl.step()
        if i%100==0:
            with torch.no_grad():
                levels_trace.append(dict(i=i,loss=loss.item(),train_hits=int((gate(mode_x).argmax(1)==mode_y).sum())))
    g={"mode."+k:w for k,w in gate.state_dict().items()}
    weights=export({**sheet.state_dict(),**g},d/"lens.npz")
    with (d/"fit.json").open("x") as out:
        json.dump(dict(**settings,rows=rows,weights=weights,gate=levels_trace,
                       more=sum(p.numel() for p in gate.parameters())),out,allow_nan=False)


def role(root,form,seed):
    from hold_role import step,init
    from parcel_world import optical as signal
    setup(seed)
    base=root/("v2routetied"+form.lower()+str(seed)*2)
    proof=json.loads((base/"results.json").read_text())
    assert digest(base/"u2400.pt")==proof["checkpoint"]
    pkt=torch.load(base/"u2400.pt",map_location="cpu",weights_only=True)
    assert pkt["through"]==2400 and pkt["config"]["seed"]==seed and pkt["config"]["form"]==form
    m=Parcel(form)
    m.load_state_dict(pkt["net"])
    m.eval()
    d=root/("v2holdmemory"+form.lower()+str(seed))
    d.mkdir()
    weights=export(m.state_dict(),d/"bank.npz")
    with np.load(d/"bank.npz",allow_pickle=False) as archive:
        p=dict(archive)
    worst=0.
    differences=0
    material=iter(practice())
    with torch.no_grad():
        for j in range(96):
            s=m.start(1)
            ns=init()
            for raw in next(material):
                x=signal(raw)
                s,out=m.advance(torch.from_numpy(x[None,None]),s)
                ns,logits=step(p,ns,x,form)
                for u,v in ((s.slow[0],ns.slow),(s.bank[0],ns.bank),(out[0],logits)):
                    worst=max(worst,float(np.max(np.abs(u.numpy()-v))))
            differences+=int(np.any(out[0].numpy().argmax(-1)!=logits.argmax(-1)))
    assert worst<.001 and not differences,(worst,differences)
    with (d/"fit.json").open("x") as out:
        json.dump(dict(seed=seed,form=form,origin=proof["checkpoint"],weights=weights,
                       params=sum(q.numel() for q in m.parameters()),checks=96,drift=worst,changed=differences),out)
    print(form,seed,worst,differences,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("part",choices=("eye","memory"))
    p.add_argument("--seeds",type=int,nargs="+",default=(1,2,3))
    p.add_argument("--cpu",action="store_true")
    q=p.parse_args()
    for k in q.seeds:
        if q.part=="eye":
            optical(q.root,k,"cpu" if q.cpu else "cuda")
        else:
            for r in ("PD4","GP4"):
                role(q.root,r,k)
