"""GATEHOUSE. Fit only the existing menu wire and replay from a fixed numeric package."""
from pathlib import Path
from shutil import disk_usage
from copy import deepcopy
import sys
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import gatehouse_cases as c
import lifecase_run as base
import lifecase_cell as l
import writewayr_run as old
from writewayr_run import cell,weights,digest,read,keep,atomic
from paperkey_cell import line
from samewindow_run import Room

PANEL="e0a932bf65323da792d561c99181e7dbeec067533f3d5e431ec237ed0a7ef9b7"
SCHEDULE=("a9226b0b11e33288c0e6660731723c044bcb4f6c26369425d3f50093a3407fb8",
          "a4a1aacc9d10597c7f95b51b05e870c137ec25895d15871d6707618cafd44533",
          "9873d7abf67c4d19f02abf7ea2a165819d3452d4d9bd59814c5d11c22e12af23")


def folder(h,a,i):
    return h/("v2gatehouse"+a+str(i))


def source(h,a,i):
    q=base.folder(h,a,i)
    p=old.folder(h,a,i)
    cfg=read(q/"settings.json")
    assert cfg["actor"]==a and cfg["seed"]==i and cfg["files"]==base.stages()
    assert cfg["torch"]==str(torch.__version__)
    path,font=base.cradle(q)
    agent=l.load(path,cfg["checkpoint"])
    assert digest(font)==cfg["font"]
    atlas=np.load(font,allow_pickle=False)
    d=agent.hand.desk
    parent=old.restore(p,digest(p/"settings.json"))
    assert weights(d.wire)==weights(parent["actual"])
    assert read(p/"restart.json")==old.repeat(p,read(p/"result.json"))
    rng=list(c.blocks(i))
    items=list(c.panels())
    assert c.signature(rng)==SCHEDULE[i-1] and c.signature(items)==PANEL
    files={k:digest(Path(__file__).with_name(k+".py"))for k in
        ("gatehouse_cases","gatehouse_run","writewayr_cell","writewayr_run","writewayr_cases",
         "writeway_run","writeway_cases","letterboxr_cell","patchcord_cell")}
    settings=dict(seed=i,actor=a,lr=c.LR,batch=c.BATCH,steps=c.STEPS,inputs=cfg["checkpoint"],
        complement=cfg["content"],lens=cfg["font"],gru=weights(parent["gru"]),software=str(torch.__version__),
        previous=digest(p/"restart.json"),panels=PANEL,course=SCHEDULE[i-1],files=files,
        settings=digest(q/"settings.json"),parameters=cell.SIZE,control=cell.COMPARE,
        threshold=cell.THRESHOLD,clip=1.,training_seed=c.SEED+i)
    return settings,d,parent,atlas,rng,items


def ids(port,text):
    return port.encode(np.frombuffer(text.encode("ascii"),dtype=np.uint8).astype(np.int16)-32)


@torch.no_grad()
def curriculum(d,blocks):
    lookup={}
    examples=[]
    batch,order=[],[]
    for pair,perm in blocks:
        both=[]
        for values in pair:
            row=[]
            for t,y in values:
                if t not in lookup:
                    lookup[t]=len(examples)
                    examples.append(ids(d.port,t))
                row.append((lookup[t],y))
            both.append(row)
        batch.append(both)
        order.append(perm)
    indices,target=torch.tensor(batch).unbind(-1)
    assert torch.equal(target[:,0],target[:,1]) and indices.shape==(c.STEPS,2,c.BATCH)
    assert indices[:,0].ne(indices[:,1]).sum(1).eq(c.BATCH//2).all()
    net=d.net.writer.reader.net
    signals,tokens=cell.signals(net,examples)
    prior=torch.stack([cell.old(t,d.route_weights)for t in examples])
    assert prior.shape==(len(examples),3)
    return examples,(tokens,prior,signals,indices,target[:,0],torch.tensor(order))


def fit(key,origin,prepared):
    tokens,prior,signals,indices,target,shuffle=prepared
    model=deepcopy(origin).train().requires_grad_(True)
    history=[]
    if key not in ("actual","gru"):
        opt=torch.optim.Adam(model.parameters(),lr=c.LR,foreach=False)
        for step in range(c.STEPS):
            pos=indices[step,int(not key.endswith("refresh"))]
            y=target[step]
            if key.endswith("sham"):y=y[shuffle[step]]
            x=tokens[pos]
            x=x[:,:int(x.ne(0).sum(1).max())]
            voltage=model(signals[x],x.ne(0))
            logits=prior[pos]+voltage.double()
            loss=F.cross_entropy(logits,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            history.append([step+1,float(loss.detach()),float(norm),
                     int(cell.pick(logits.detach()).eq(y).sum()),int(x.ne(0).sum())])
        assert weights(origin)!=weights(model) and history[0][2]>0.
    return model.eval().requires_grad_(False),history


@torch.no_grad()
def render(d,atlas,i,items):
    rows=[]
    ink=[]
    for j,(panel,group,y,t) in enumerate(items):
        for layout in (0,1):
            world=Room(atlas,c.sw.spec(i,layout*2))
            world.announce(t)
            rgb=world.frame()
            raw=line(d.w,rgb,68)
            seen=d.port.encode(raw)if raw is not None and len(raw)else []
            reference=ids(d.port,t)
            clear=int(raw is not None and bytes((raw+32).astype(np.uint8))==t.encode("ascii"))
            assert not clear or seen==reference
            rows.append(dict(n=j,panel=panel,group=group,want=y,layout=layout,
                wording=c.signature(t),sensed=c.signature(seen),seen=clear,
                signal=l.code(rgb),pieces=len(seen)))
            ink.append(seen)
    return rows,ink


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
        out.append(dict(**meta,values={key:change[key].get(k,(-1,[]))for key in c.ARMS}))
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
        assert cache[sig]=={key:change[key][k][0]for key in c.ARMS}
    return dict(decisions=out,verified=len(cache),drift=delta)


def restore(p,setup):
    record=read(p/"fit.json")
    assert record["setup"]==setup and digest(p/"contacts.npz")==record["digest"]
    result={}
    with np.load(p/"contacts.npz",allow_pickle=False)as raw:
        for name in c.ARMS:
            data={k[len(name)+1:]:torch.from_numpy(raw[k])for k in raw.files if k.startswith(name+".")}
            out=cell.Current("gru" if name.startswith("g")else "actual")
            out.load_state_dict(data,strict=True)
            assert weights(out)==record["arms"][name]["after"]
            result[name]=out.eval().requires_grad_(False)
    return result


def train(p,setup,parent,prepared):
    arms={}
    packet={}
    for key in c.ARMS:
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
    assert phase in ("check","train","replay")and i in (1,2,3)and a in l.FAMILIES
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
    print("GATEHOUSE",a,i,phase,checks["count"],len(rows),checks["rendered"],flush=True)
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
    if phase=="replay":keep(p/"restart.json",dict(result=receipt,setup=seal))
    print("GATEHOUSE",phase,result["verified"],result["drift"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
