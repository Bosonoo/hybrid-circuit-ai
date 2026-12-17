"""Equal-exposure training of whole-line and local inhibitory contacts."""
import argparse
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

import assembly
import balance
import checkpoint as ck
import contract as io
from inhibit import Separate,Local,regroup,trace_features
import paper_window as w
import teach_pairs
from trainer import now
import word_world as env
from word_contact import unpack


def local_patterns(net,pad,messages):
    # Compact duplicate current patterns in the practice loss only. Every
    # phrase must have been read exactly in the actual on-policy replay.
    # An index for a padded position never participates in max or sum.
    features={}
    scans=[]
    n=max(map(len,messages))
    for line in messages:
        previous=earlier=-1
        scan=[]
        for s in pad.encode(line):
            key=(s,previous,earlier)
            scan.append(features.setdefault(key,len(features)))
            earlier,previous=previous,s
        scans.append(scan+[-1]*(n-len(scan)))
    lookup=torch.as_tensor(scans,device=pad.device)
    v=torch.as_tensor(list(features),device=pad.device)
    a,b,c=net.random_contacts.unbind(0)
    last=b[v[:,1]]*(v[:,1:]>=0)[:,:1]
    older=c[v[:,2]]*(v[:,2:]>=0)
    currents=a[v[:,0]]*(.4+.7*last+last*older)
    return currents,lookup


def sum_current(currents,lookup):
    # Use the time order of the live integrator. The full table of
    # letter-level observations is used only for verification.
    charge=currents.new_zeros((len(lookup),currents.shape[1]))
    for col in lookup.unbind(1):
        charge=charge+.06*currents[col]*(col>=0)[:,None]
    return charge


def peaks(net,currents,lookup):
    val=net.retina.inhibit(currents).squeeze(-1)
    return val[lookup].masked_fill(lookup<0,-torch.inf).amax(1,keepdim=True)


@torch.no_grad()
def verify(net,pad,origin):
    messages,_=balance.practice(net.core.seed,3)
    scene=env.sheet(pad,messages,origin)
    prev=w.initial(net,scene)
    post,record=w.Loop(net,pad,scene).run(scene,prev,env.FRAMES)
    read=teach_pairs.printed(pad,record)
    actual=[r["heard"] for r in read]
    assert all(r["end"]==1 and len(r["heard"])>0 for r in read)
    currents,lookup=local_patterns(net,pad,actual)
    restore=sum_current(currents,lookup)
    if isinstance(net,Local):
        restore[:,-1:]=peaks(net,currents,lookup).sigmoid()
    signal=unpack(post.live.retina)[0]
    gap=float((restore-signal).abs().amax())
    assert gap<=1.e-5,gap
    return dict(tested=len(read),gap=gap,exact=sum(a==b for a,b in zip(actual,messages)))


def train(a):
    balance.validate()
    cls=Separate if a.mode=="split" else Local
    old=teach_pairs.prepare(a.checkpoint,"cpu")
    seed=old.core.seed
    net=cls(seed)
    net.load_state_dict(old.state_dict(),strict=True)
    net.core.refresh()
    net.requires_grad_(False)
    net.retina.discharge.requires_grad_(True)
    net.to(a.device).eval()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    source=ck.source()
    pad=w.Pad(a.device)
    cfg=io.Config(seed=seed,batch=128,ticks=env.FRAMES,stage="rehearse_"+a.mode,
                  horizon=250,device=a.device,lr=.01)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,stage=cfg.stage,
        first=1,last=250,device=a.device,curriculum="balance",sources=source,at=now(),
        os_input=False,usd=0,dimensions=net.dimensions(net.initial(1))))
    start=time.perf_counter()
    x,y,state,sheet,rows,distinct=teach_pairs.collect(net,pad,balance)
    wall=time.perf_counter()-start
    ck.record(folder/"practice.json",dict(lessons=rows,distinct=distinct,elapsed=wall))
    assert torch.equal(y.bincount(),torch.full((4,),256,device=a.device))
    assert all(q["exact"]==128 and q["touched"]==q["applied"]==q["keys"]==q["buttons"]==q["motion"]==0
               for q in rows)
    phrases=[line for j in range(8) for line in balance.practice(seed,j)[0]]
    current,index=local_patterns(net,pad,phrases)
    charge=sum_current(current,index)
    if cls is Local:
        charge[:,-1:]=peaks(net,current,index).detach().sigmoid()
    gap=float((x-charge).abs().amax())
    assert gap<=1.e-5,gap
    params=list(net.retina.discharge.parameters())
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    first=trace_features(x)
    permit=y>0
    positives=torch.nonzero(permit).flatten()
    positive_wt=first.new_tensor([3.])
    target=(~permit).float()[:,None]

    def readout():
        values=net.retina.discharge(first)
        veto=values[:,:1] if cls is Separate else peaks(net,current,index)
        return veto,values[:,1:]

    @torch.no_grad()
    def count():
        return int((regroup(*readout()).argmax(-1)==y).sum())

    initial=count()
    for step in range(1,251):
        opt.zero_grad(set_to_none=True)
        veto,gesture=readout()
        loss1=F.binary_cross_entropy_with_logits(veto,target,pos_weight=positive_wt)
        loss2=F.cross_entropy(gesture[positives],y[positives]-1)
        loss=(loss1+loss2)*.5
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1,10,25,50,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=step,grad=float(grad),loss=float(loss.detach()),
                    inhibition=float(loss1.detach()),gesture=float(loss2.detach()),correct=count()))
    final=count()
    doc=dict(initial=initial,final=final,n=len(y),distinct=distinct,
        exact=sum(z["exact"] for z in rows),keys=sum(z["keys"] for z in rows),
        buttons=sum(z["buttons"] for z in rows),motion=sum(z["motion"] for z in rows),
        practice_gap=gap,local_patterns=len(current))
    path=ck.save(folder,net,opt,sched,state._asdict(),sheet._asdict(),cfg,250,source,
             dict(parent=a.checkpoint,practice=doc))
    pt=ck.reference(path)
    restored,d=assembly.load(pt,a.device)
    assert ck.differences(restored.cpu().state_dict(),d["model"])==0
    assert ck.differences(net.cpu().state_dict(),d["model"])==0
    live=verify(restored.to(a.device),pad,env.PRACTICE+1009*3+seed)
    ck.record(folder/"summary.json",dict(seed=seed,through=250,step=250,seconds=wall,
        elapsed=time.perf_counter()-start,checkpoint=pt,verified=True,per_stream=8*env.FRAMES,
        **doc,after=live,usd=0))
    print(pt,doc,live,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--mode",choices=("split","local"),required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    train(cli.parse_args())
