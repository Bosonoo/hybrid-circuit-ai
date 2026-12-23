"""GATEHOUSER. Same requests, sensor, parent, contacts and release rules.

Partial reuse of GATEHOUSE numerical training, serialization and scoring.
Add a divergence penalty on the earlier half of each *practice* batch.
"""
from pathlib import Path
import sys
import os
import json
from shutil import disk_usage
from copy import deepcopy
import time
import torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import gatehouse_run as pre
from gatehouse_run import (base,old,c,read,weights,cell,keep,atomic,digest,curriculum,render)
from casting_build import location,host,files,FAMILY,stamp

ORIGINAL=c.ARMS
ARMS=ORIGINAL+("anchor","other","ganchor","gother")
RESTORE=4.
TEMP=2.


def folder(h,a,i):
    return h/("v2gatehouser"+a+str(i))


def source(h,a,i):
    p=location(h,a,i)
    cfg=read(p/"settings.json")
    v=read(p/"verified.json")
    assert v["setup"]==digest(p/"settings.json") and v["files"]==stamp(files())
    assert cfg["seed"]==i and cfg["actor"]==a and cfg["files"]==files()
    assert cfg["content"]==v["content"] and cfg["torch"]==str(torch.__version__)
    if i>1:
        for name in FAMILY:
            prior=folder(h,name,1)
            report=read(prior/"restart.json")
            assert report["reference"] and report["result"]==digest(prior/"result.json")
            assert read(prior/"settings.json")["runner"]==digest(Path(__file__))
    path,font=base.cradle(p)
    d=host(a).load(path,cfg["checkpoint"]).hand.desk
    assert digest(font)==cfg["font"]
    q=old.folder(h,a,i)
    parent=old.restore(q,digest(q/"settings.json"))
    assert weights(d.wire)==weights(parent["actual"])
    assert read(q/"restart.json")==old.repeat(q,read(q/"result.json"))
    schedule=list(c.blocks(i))
    panel=list(c.panels())
    assert c.signature(schedule)==pre.SCHEDULE[i-1] and c.signature(panel)==pre.PANEL
    assert not set(x[-1] for x in panel)&set(t for pair,_ in schedule for course in pair for t,_ in course)
    brief=dict(actor=a,seed=i,lr=c.LR,steps=c.STEPS,batch=c.BATCH,clip=1.,
        inputs=cfg["checkpoint"],content=cfg["content"],lens=cfg["font"],
        course=pre.SCHEDULE[i-1],panels=pre.PANEL,training_seed=i+c.SEED,
        parent=digest(p/"verified.json"),prior=digest(q/"restart.json"),
        baseline=weights(parent["actual"]),gru=weights(parent["gru"]),
        parameters=cell.SIZE,control=cell.COMPARE,threshold=cell.THRESHOLD,
        penalty=RESTORE,temp=TEMP,arms=list(ARMS),runner=digest(Path(__file__)),
        files={k:digest(Path(__file__).with_name(k+".py"))for k in
              ("gatehouse_run","gatehouse_cases","writewayr_run","writewayr_cases",
               "writewayr_cell","casting_build","paperkey_cell","samewindow_world")},
        version=str(torch.__version__))
    return brief,d,parent,np.load(font,allow_pickle=False),schedule,panel


def fit(key,origin,prepared):
    if key in ORIGINAL:return pre.fit(key,origin,prepared)
    tokens,prior,signals,indices,target,_=prepared
    model=deepcopy(origin).train().requires_grad_(True)
    history=[]
    opt=torch.optim.Adam(model.parameters(),lr=c.LR,foreach=False)
    for step in range(c.STEPS):
        pos=indices[step,1]
        retain=indices[step,0].eq(pos)
        assert int(retain.sum())==27
        x=tokens[pos]
        x=x[:,:int(x.ne(0).sum(1).max())]
        y=target[step]
        sensory=signals[x]
        real=x.ne(0)
        with torch.no_grad():
            before=prior[pos[retain]]+origin(sensory[retain],real[retain]).double()
            response=(before/TEMP).softmax(-1)
            if key.endswith("other"):
                response=torch.roll(response,1+step%26,0)
        logits=prior[pos]+model(sensory,real).double()
        base_loss=F.cross_entropy(logits,y)
        guard=F.kl_div((logits[retain]/TEMP).log_softmax(-1),response,
                       reduction="batchmean")*(TEMP**2)
        loss=base_loss+RESTORE*guard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([step+1,float(loss.detach()),float(norm),
            int(cell.pick(logits.detach()).eq(y).sum()),int(real.sum()),
            float(base_loss.detach()),float(guard.detach())])
    assert history[0][2]>0. and weights(model)!=weights(origin)
    if key.endswith("anchor"):assert abs(history[0][-1])<1.e-8
    return model.eval().requires_grad_(False),history


@torch.no_grad()
def exam(d,models,rows,ink):
    out=[]
    net=d.net.writer.reader.net
    indexes=[k for k,x in enumerate(ink) if x]
    active=[ink[k]for k in indexes]
    signals,token=cell.signals(net,active)
    original=torch.stack([cell.old(x,d.route_weights)for x in active])
    change={}
    for key,obj in models.items():
        logits=original+obj(signals[token],token.ne(0)).double()
        choice=cell.pick(logits)
        p=logits.softmax(-1)
        change[key]={idx:(int(choice[n]),[float(z)for z in p[n]])for n,idx in enumerate(indexes)}
    for k,meta in enumerate(rows):
        out.append(dict(**meta,values={key:change[key].get(k,(-1,[]))for key in ARMS}))
    # No signal never earns a pass here, even on a refusal.
    # Verify that the actual renderer and parent's unbatched goal path make
    # the same decision as the factored projection on all additional tests.
    cache={}
    state=old.prefix(net,[])
    delta=0.
    for k in indexes:
        row=rows[k]
        if row["panel"]not in ("desk","fresh_ordinary","fresh_order"):continue
        x=ink[k]
        sig=tuple(x)
        if sig not in cache:
            front,_=old.forward(net,x,state)
            drift=float((front-signals[torch.tensor([x])]).abs().max())
            delta=max(delta,drift)
            assert drift<=1.e-5
            prior=cell.old(x,d.route_weights)
            data={}
            for name,obj in models.items():
                v=prior+obj.current(front)[0].double()
                data[name]=int(cell.pick(v[None])[0])
            cache[sig]=data
        assert cache[sig]=={key:change[key][k][0]for key in ARMS}
    return dict(decisions=out,verified=len(cache),drift=delta)


def restore(p,setup):
    record=read(p/"fit.json")
    assert record["setup"]==setup and digest(p/"contacts.npz")==record["digest"]
    result={}
    with np.load(p/"contacts.npz",allow_pickle=False)as raw:
        for name in ARMS:
            data={k[len(name)+1:]:torch.from_numpy(raw[k])for k in raw.files if k.startswith(name+".")}
            out=cell.Current("gru" if name.startswith("g")else "actual")
            out.load_state_dict(data,strict=True)
            assert weights(out)==record["arms"][name]["after"]
            result[name]=out.eval().requires_grad_(False)
    return result


def train(p,setup,parent,prepared):
    arms={}
    packet={}
    for key in ARMS:
        net=parent["gru" if key.startswith("g") else "actual"]
        start=time.monotonic()
        model,trace=fit(key,net,prepared)
        arms[key]=dict(trace=trace,before=weights(net),after=weights(model),seconds=time.monotonic()-start)
        for k,v in model.state_dict().items():packet[key+"."+k]=v.detach().numpy()
        print(key,len(trace),round(arms[key]["seconds"],2),flush=True)
    def save(x):
        with x.open("xb")as f:np.savez(f,**packet)
    dest=p/"contacts.npz"
    if not dest.exists():atomic(dest,save)
    keep(p/"fit.json",dict(setup=setup,digest=digest(dest),arms=arms))


def run(h,a,i,phase):
    assert phase in ("check","train","replay")and i in (1,2,3)and a in FAMILY
    assert sys.flags.isolated and not sys.flags.optimize and disk_usage(h).free>14*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,d,parent,atlas,blocks,items=source(h,a,i)
    net=d.net.writer.reader.net
    before=old.book.checksum(net)
    p=folder(h,a,i)
    examples,prepared=curriculum(d,blocks)
    sanity=old.checks(net,d.route_weights,(examples,),i)
    rows,ink=render(d,atlas,i,items)
    checks=dict(known=before,contact=sanity,count=len(examples),cases=len(rows),
        rendered=sum(x["seen"]for x in rows),measures=c.signature(rows))
    print("GATEHOUSER",a,i,phase,checks["count"],len(rows),checks["rendered"],flush=True)
    if phase=="check":return
    p.mkdir(exist_ok=True)
    seal=keep(p/"settings.json",cfg)
    keep(p/"check.json",checks)
    if phase=="train" and not (p/"fit.json").exists():train(p,seal,parent,prepared)
    models=restore(p,seal)
    result=exam(d,models,rows,ink)
    assert old.book.checksum(net)==before
    if phase=="replay":assert (p/"result.json").is_file()
    receipt=keep(p/"result.json",dict(setup=seal,fit=digest(p/"fit.json"),
                check=digest(p/"check.json"),**json.loads(json.dumps(result))))
    if phase=="replay":
        earlier=pre.folder(h,a,i)
        ref=""
        if i==1:
            old_fit=read(earlier/"fit.json")
            fresh=read(p/"fit.json")
            for name in ORIGINAL:
                for field in ("before","after","trace"):
                    assert old_fit["arms"][name][field]==fresh["arms"][name][field],(name,field)
            ref=digest(earlier/"result.json")
            assert read(earlier/"restart.json")["result"]==ref
            compare=read(earlier/"result.json")
            new=read(p/"result.json")
            assert compare["verified"]==new["verified"]
            for prior,current in zip(compare["decisions"],new["decisions"],strict=True):
                same={k:v for k,v in current.items() if k!="values"}
                same["values"]={k:current["values"][k]for k in ORIGINAL}
                assert same==prior
        keep(p/"restart.json",dict(result=receipt,setup=seal,reference=ref))
    print("GATEHOUSE",phase,result["verified"],result["drift"],flush=True)

if __name__=="__main__":
    home=Path(sys.argv[1]).resolve()
    assert home==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    run(home,sys.argv[2],int(sys.argv[3]),sys.argv[4])
