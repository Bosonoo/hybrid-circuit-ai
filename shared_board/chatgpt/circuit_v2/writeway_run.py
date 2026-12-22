"""WRITEWAY. Use the open SCRIPTORIUM request voltages, one additional neutral connection."""
from pathlib import Path
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import sys
from hashlib import sha256
from shutil import disk_usage
import time
import random
import torch
import numpy as np
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writeway_cases as task
import writeway_cell as cell
import scriptorium_play as book
import draftroomr_run as old
import inkwell_cell as prior
from draftroomr_run import eye,historical
from book_train import digest,store,atomic
from scriptorium_play import read

LOCK="b811cdcf1f1432eaf8efae642b0922ba69d79589393d18dcf8a4557a1c1750d6"
from writeway_cases import signature,SEED,FITS,MODES,STEPS,LR,BATCH


def folder(h,a,i):
    return h/("v2writeway"+a+str(i))


def hash_tensor(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def weights(module):
    return signature({k:hash_tensor(v) for k,v in module.state_dict().items()})


def keep(f,obj):
    if not f.exists():
        store(f,obj)
    assert read(f)==obj
    return digest(f)


def course(port,i):
    lookup={}
    text=[]
    ids=[]
    y=[]
    for batch in task.schedule(i):
        front=[]
        labels=[]
        for t,k in batch:
            if t not in lookup:
                lookup[t]=len(text)
                text.append(port.encode(eye.clean(t)))
            front.append(lookup[t])
            labels.append(k)
        ids.append(front)
        y.append(labels)
    items=torch.tensor(ids)
    label=torch.tensor(y)
    assert items.shape==label.shape==(STEPS,BATCH) and all(text)
    ticks=sum(len(text[j]) for r in ids for j in r)
    order=[list(range(BATCH)) for _ in range(STEPS)]
    rng=random.Random(SEED+4103+i)
    for seq in order:
        # A single cyclic shift after a random permutation gives no fixed point.
        ring=rng.sample(range(BATCH),BATCH)
        for a,b in zip(ring,ring[1:]+ring[:1],strict=True):
            seq[a]=b
        assert all(k!=s for k,s in enumerate(seq))
    perm=torch.tensor(order)
    return text,items,label,perm,dict(deck=signature(text),seating=signature(ids),labels=signature(y),
              words=ticks,examples=items.numel(),different=len(text),permutation=signature(order))


def config(h,a,i,receipt,details,pins):
    assert task.lock()==LOCK and task.prior.seal()==old.LOCK
    assert prior.THRESHOLD==.65 and prior.GAIN==8. and a in task.ACTORS and i in (1,2,3)
    return dict(actor=a,seed=i,course="open",old=old.LOCK,source=receipt,contact=hash_tensor(pins),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in
        ("writeway_run","writeway_cell","writeway_cases","longview_cell","draftroomr_run",
         "inkwell_cell","scriptorium_cell","scriptorium_play","keyway_cell","draftroomr_cases")},
        schedule=details,probes=LOCK,parameters=cell.SIZE,steps=STEPS,lr=LR,clip=1.,threshold=cell.THRESHOLD,
        batch=BATCH,added=6,optimizer="adam",decay=0.,torch=str(torch.__version__),cpu_threads=1)


def classifier(i):
    torch.manual_seed(SEED+23*i)
    return cell.Ordered()


def train(net,pins,i,course):
    examples,which,y,shuffle,_=course
    with torch.no_grad():
        z=cell.signals(net,examples)
        bag=cell.signals(net,[sorted(t) for t in examples])
        before=torch.stack([cell.old(t,pins) for t in examples])
    fit={}
    setup=classifier(i)
    origin=weights(setup)
    assert torch.equal(setup(z).detach().double()+before,before)
    models={}
    for mode in FITS:
        model=classifier(i)
        assert weights(model)==origin
        opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
        records=[]
        for s in range(STEPS):
            idx=which[s]
            x=(bag if mode=="sorted" else z)[idx]
            if mode=="sham":
                x=x[shuffle[s]]
            raw=before[idx]+model(x).double()
            loss=F.cross_entropy(raw,y[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g0=float(model.reduce.weight.grad.norm())
            g1=float(model.returning.weight.grad.norm())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            records.append(dict(update=s+1,loss=float(loss.detach()),norm=float(norm),first=g0,last=g1,
                   correct=int(cell.pick(raw.detach()).eq(y[s]).sum())))
        assert records[0]["first"]==0 and records[0]["last"]>0 and records[1]["first"]>0
        model.eval().requires_grad_(False)
        assert weights(model)!=origin
        fit[mode]=dict(pre=origin,final=weights(model),trace=records)
        models[mode]=model
        print("WRITEWAY",mode,records[0]["correct"],records[-1]["correct"],flush=True)
    return models,fit


def write(p,models,fit,setup):
    data=p/"contacts.pt"
    if not data.exists():
        atomic(data,lambda q:torch.save({k:v.state_dict() for k,v in models.items()},q))
    keep(p/"fit.json",dict(setup=setup,digest=digest(data),arms=fit))


def restore(p,setup):
    record=read(p/"fit.json")
    assert record["setup"]==setup and record["digest"]==digest(p/"contacts.pt")
    raw=torch.load(p/"contacts.pt",map_location="cpu",weights_only=True)
    result={}
    assert set(raw)==set(FITS)
    for name,tensors in raw.items():
        out=cell.Ordered()
        out.load_state_dict(tensors)
        assert weights(out)==record["arms"][name]["final"]
        result[name]=out.eval().requires_grad_(False)
    return result


def render(h,port,i):
    panels,aside,base=old.material(h,i,port)
    panels["aside"]=aside
    lens,proof=eye.load(h/"v2keywaylens","lines")
    bank,ref=eye.atlas(h)
    assert base["lens"]==proof["weights"] and base["atlas"]==ref
    for part in task.PANELS[:2]:
        result=[]
        for j,group in task.blocks():
            family=task.SEED+7919*i
            layout=eye.layout(family,j,i-1)
            rolls=[]
            for y,text in group:
                world=eye.Reading(bank,layout.copy(),text)
                if part=="rotated":
                    world.labels=world.labels[1:]+world.labels[:1]
                frame=world.frame()
                raw=eye.line(lens["light"],frame,68)
                seen=port.encode(raw) if raw is not None and len(raw) else []
                original=eye.clean(text)
                gold=port.encode(original)
                exact=int(raw is not None and np.array_equal(original,raw))
                panel=dict(j=j,y=y,screen=eye.picture(frame),message=signature(text),exact=exact,
                   outside=eye.picture(historical.without_line(frame,len(text))))
                result.append((panel,gold,seen))
                rolls.append(tuple(world.labels))
            assert result[-3][1]!=result[-2][1] and sorted(result[-3][1])==sorted(result[-2][1])
            assert len({v[0]["outside"] for v in result[-3:]})==1
            assert len(set(rolls))==1
        panels[part]=result
    assert all(a[0]["outside"]!=b[0]["outside"] for a,b in zip(panels["clear"],panels["rotated"],strict=True))
    panels["history"]=panels["clear"]
    panels["rotated_history"]=panels["rotated"]
    earlier=[]
    for j,t in enumerate(task.HISTORY):
        xy=eye.layout(task.SEED+177*i,j,i-1)
        frame=eye.Reading(bank,xy,t).frame()
        x=eye.line(lens["light"],frame,68)
        assert x is not None and np.array_equal(eye.clean(t),x)
        earlier.append(port.encode(x))
    return panels,earlier,base

def group(panel,meta,j):
    if panel=="aside":
        return int(meta["m"])*100+int(meta["j"])
    return int(meta["j"])


def prefix(net,seq):
    tokens=torch.tensor([[0,1,*seq,3,2,3]] if seq else [[0]])
    _,state=net(tokens)
    return state


def compare(net,pins,ids,start,addition=None):
    tokens=torch.tensor([[1,*ids,3,2]])
    auxiliary=cell.fast_request(net,tokens,start[-2])
    _,body=net(tokens,start)
    gap=max(float((u-v).abs().max()) for u,v in zip(auxiliary,body[-2],strict=True))
    assert gap<=1e-5
    if addition is not None:
        assert torch.equal(cell.route(ids,pins,body,addition),cell.route(ids,pins,body))
    return dict(gap=gap,values=hash_tensor(body[-2][0]),previous=hash_tensor(start[-2][0]))


@torch.no_grad()
def checks(net,pins,plan,i):
    model=classifier(i)
    samples=plan[0]
    start=prefix(net,[])
    later=prefix(net,samples[-1])
    out=[]
    for state in (start,later):
        for j in (0,1,2,3):
            out.append(compare(net,pins,samples[j],state,model))
    assert len({t["previous"] for t in out})==2
    return out


def save_result(p,measure):
    setup=digest(p/"settings.json")
    witness=digest(p/"check.json")
    weights_file=digest(p/"fit.json")
    return dict(setup=setup,check=witness,trained=weights_file,**measure)


@torch.no_grad()
def exam(net,port,pins,models,frames):
    screens,earlier,sources=frames
    roots=[prefix(net,z) for z in ([],*earlier)]
    proofs=[]
    observations=[]
    for panel,data in screens.items():
        # Select *previous* state by the assigned earlier scenario, common
        # to all three targets. No label enters any current.
        origins=[1+(r[0]["j"]%len(earlier)) if panel.endswith("history") else 0 for r in data]
        init=tuple(torch.cat([roots[k][-2][r] for k in origins]) for r in range(len(roots[0][-2])))
        index=[j for j,(_,gold,x) in enumerate(data) if x]
        seen=[data[j][2] for j in index]
        pri=tuple(t[index] for t in init)
        z=cell.signals(net,seen,pri)
        zs=cell.signals(net,[sorted(t) for t in seen],pri)
        base=torch.stack([cell.old(t,pins) for t in seen])
        all_={"original":base,"disconnected":base+torch.zeros_like(base)}
        for key,obj in models.items():
            all_[key]=base+obj(zs if key=="sorted" else z).double()
        assert set(all_)==set(MODES)
        if panel in ("clear","history"):
            # Confirm full forward parity on every new calibrated presentation.
            for j,idx in enumerate(index):
                word=seen[j]
                trial=compare(net,pins,word,roots[origins[idx]])
                tokens=torch.tensor([[1,*word,3,2]])
                current=cell.fast_request(net,tokens,roots[origins[idx]][-2])[0]
                trial["batched"]=float((current-z[j:j+1]).abs().max())
                assert trial["batched"]<=1e-5
                proofs.append(dict(panel=panel,idx=idx,**trial))
        mapping={k:r for r,k in enumerate(index)}
        for j,(meta,_,actual) in enumerate(data):
            where=mapping.get(j)
            b=dict(panel=panel,idx=j,group=group(panel,meta,j),y=meta["y"],origin=origins[j],
                  exact=meta["exact"],message=meta["message"],screen=meta["screen"],outside=meta["outside"],
                  seen=signature(actual),n=len(actual),pre=hash_tensor(init[0][j]),
                  state=hash_tensor(z[where]) if actual else "",bag=signature(sorted(actual)))
            for mode in MODES:
                if actual:
                    scores=all_[mode][where]
                    p=scores.softmax(-1)
                    v=cell.pick(scores)
                    level=p.tolist()
                    status=hash_tensor(scores)
                else:
                    v=-1
                    status=""
                    level=[0.,0.,0.]
                observations.append(dict(**b,mode=mode,action=int(v),levels=status,
                   draft=level[0],chat=level[1],idle=level[2]))
    totals=task.score(observations)
    for u in totals:
        if u["mode"] in ("original","sorted") and u["panel"] in task.PANELS and u["n"]==u["read"]:
            assert u["identical"]==16
    return dict(rows=observations,inputs=sources,checks=proofs,summary=totals,decision=task.judge(totals))


def repeat(p,report):
    return dict(result=digest(p/"result.json"),setup=report["setup"],trained=report["trained"],
             records=signature(report["rows"]),count=len(report["rows"]),outcome=signature(report["decision"]))


def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("test","fit","all","restart")
    assert disk_usage(h).free>=15_000_000_000
    p=folder(h,a,i)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reader,port,receipt=book.inherited(h,a,i,"open")
    pins,_,_=prior.train(port,task.prior.base.practice())
    archive=h/("v2inkwell"+a+str(i))/"settings.json"
    if archive.exists():
        assert hash_tensor(pins)==read(archive)["pins"]
    plan=course(port,i)
    model=reader.net
    cfg=config(h,a,i,receipt,plan[-1],pins)
    before=checks(model,pins,plan,i)
    frames=render(h,port,i) if phase!="fit" else None
    print("loaded",a,i,cfg["source"]["count"],cfg["parameters"],max(z["gap"] for z in before),flush=True)
    if phase=="test":
        print(len(frames[0]),len(frames[1]),len(plan[0]),flush=True)
        return
    p.mkdir(exist_ok=True)
    if phase=="restart":
        assert (p/"result.json").exists() and (p/"fit.json").exists()
    setup=keep(p/"settings.json",cfg)
    keep(p/"check.json",dict(setup=setup,checks=before))
    if not (p/"fit.json").exists():
        models,notes=train(model,pins,i,plan)
        write(p,models,notes,setup)
        del models
    actors=restore(p,setup)
    if phase=="fit":
        return
    measured=exam(model,port,pins,actors,frames)
    assert book.checksum(model)==receipt["sha256"]
    record=save_result(p,measured)
    keep(p/"result.json",record)
    if phase=="restart":
        keep(p/"restart.json",repeat(p,record))
    print("WRITEWAY",phase,a,i,record["decision"][1],flush=True)


if __name__=="__main__":
    start=time.monotonic()
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
    print("WRITEWAY seconds",time.monotonic()-start,flush=True)
