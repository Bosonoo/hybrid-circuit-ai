"""WRITEWAYR. One owner exposure. The old writer and its predictions are frozen."""
from pathlib import Path
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import sys
from shutil import disk_usage
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writewayr_cell as cell
import writewayr_cases as task
from writewayr_cases import FITS,MODES,STEPS,SEED,LR,BATCH,signature
import writeway_run as old
from writeway_run import (book,prior,eye,digest,keep,hash_tensor,read,weights,course,atomic,
            group,prefix,save_result,repeat,write,np,historical)

LOCK="8b84c4520bac73304fc99341877234d00f83ed191a02388db63633eaa16bfe6f"


def folder(h,a,i):
    return h/("v2writewayr"+a+str(i))


def reference(h,a,i,get=read):
    p=old.folder(h,a,i)
    r=get(p/"result.json")
    assert get(p/"restart.json")==old.repeat(p,r)
    cfg=get(p/"settings.json")
    assert cfg["probes"]==old.LOCK and r["setup"]==digest(p/"settings.json")
    return cfg,r["summary"],digest(p/"restart.json")


def config(h,a,i,receipt,details,pins):
    assert task.lock()==LOCK
    before,_,stamp=reference(h,a,i)
    assert before==old.config(h,a,i,receipt,details,pins)
    return dict(before,previous=stamp,probes=LOCK,gru=cell.COMPARE,size=16,
           fresh_code={k:digest(Path(__file__).with_name(k+".py")) for k in
               ("writewayr_run","writewayr_cell","writewayr_cases","letterboxr_cell","book_cell")})


def classifier(i,mode):
    torch.manual_seed(SEED+23*i)
    return cell.Current("gru" if mode=="gru" else "actual")


def train(net,pins,i,plan):
    examples,which,y,shuffle,_=plan
    with torch.no_grad():
        signals,ids=cell.signals(net,examples)
        order=cell.inputs(examples,sort=True)
        before=torch.stack([cell.old(t,pins) for t in examples])
    fitted={}
    models={}
    for mode in FITS:
        model=classifier(i,mode)
        origin=weights(model)
        if mode in ("sorted","sham"):
            assert origin==fitted["actual"]["pre"]
        opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
        records=[]
        for s in range(STEPS):
            idx=which[s]
            take=idx[shuffle[s]] if mode=="sham" else idx
            seq=(order if mode=="sorted" else ids)[take]
            seq=seq[:,:int(seq.ne(0).sum(1).max())]
            delta=model(signals[seq],seq.ne(0)).double()
            raw=before[idx]+delta
            if s==0:
                assert torch.equal(before[idx],raw)
            loss=F.cross_entropy(raw,y[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            first=model.recur.weight_ih_l0 if mode=="gru" else model.drive.weight
            g0=float(first.grad.norm())
            g1=float(model.returning.weight.grad.norm())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            records.append(dict(update=s+1,loss=float(loss.detach()),norm=float(norm),first=g0,last=g1,
                    correct=int(cell.pick(raw.detach()).eq(y[s]).sum())))
        assert records[0]["first"]==0 and records[0]["last"]>0 and records[1]["first"]>0
        model.eval().requires_grad_(False)
        assert weights(model)!=origin
        fitted[mode]=dict(pre=origin,final=weights(model),trace=records)
        models[mode]=model
        print("WRITEWAYR",mode,records[0]["correct"],records[-1]["correct"],flush=True)
    return models,fitted


def restore(p,setup):
    record=read(p/"fit.json")
    assert record["setup"]==setup and record["digest"]==digest(p/"contacts.pt")
    raw=torch.load(p/"contacts.pt",map_location="cpu",weights_only=True)
    result={}
    assert set(raw)==set(FITS)
    for name,tensors in raw.items():
        out=classifier(0,name)
        out.load_state_dict(tensors)
        assert weights(out)==record["arms"][name]["final"]
        result[name]=out.eval().requires_grad_(False)
    return result


def render(h,port,i):
    panels,earlier,base=old.render(h,port,i)
    lens,proof=eye.load(h/"v2keywaylens","lines")
    bank,ref=eye.atlas(h)
    for part in task.NEW[:2]:
        result=[]
        for j,group0 in task.blocks():
            layout=eye.layout(SEED+709181+7919*i,j,i-1)
            for y,text in group0:
                world=eye.Reading(bank,layout.copy(),text)
                if part=="extra_rotated":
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
            assert result[-3][1]!=result[-2][1] and sorted(result[-3][1])==sorted(result[-2][1])
            assert len({v[0]["outside"] for v in result[-3:]})==1
        panels[part]=result
    panels["extra_history"]=panels["extra"]
    panels["extra_rotated_history"]=panels["extra_rotated"]
    assert all(a[0]["outside"]!=b[0]["outside"] for a,b in zip(
             panels["extra"],panels["extra_rotated"],strict=True))
    return panels,earlier,base


def forward(net,ids,state):
    # Observe the actual incoming voltages without modifying them.
    taps=[]
    with net.goal.contacts.register_forward_hook(lambda m,args,res:taps.append(res)):
        _,updated=net(torch.tensor([[1,*ids,3,2]]),state)
    assert len(taps)==1 and taps[0].shape==(1,len(ids)+3,128)
    return taps[0][:,1:-2],updated


def compare(net,pins,ids,start,model):
    front,body=forward(net,ids,start)
    mask=torch.ones(front.shape[:2],dtype=torch.bool)
    x=cell.contact(net,torch.tensor([ids]))
    gap=float((x-front).abs().max())
    assert gap<=1.e-5
    carry=front.new_zeros(1,16)
    for t in front.unbind(1):
        carry=model.tick(model.drive(t),carry)
    z=model.unfold(front,mask)
    delta=float((z-carry).abs().max())
    assert delta<=1.e-5
    return dict(gap=gap,delta=delta,values=hash_tensor(z),previous=hash_tensor(start[-2][0]),
          state=hash_tensor(body[-2][0]),source=hash_tensor(front)),z


@torch.no_grad()
def checks(net,pins,plan,i):
    model=classifier(i,"actual")
    samples=plan[0]
    start=prefix(net,[])
    later=prefix(net,samples[-1])
    out=[]
    for state in (start,later):
        for j in (0,1,2,3):
            r,z=compare(net,pins,samples[j],state,model)
            base=cell.old(samples[j],pins)
            assert torch.equal(base,base+model.returning(z).squeeze(0))
            out.append(r)
    assert len({t["previous"] for t in out})==2
    assert all(out[j]["values"]==out[j+4]["values"] for j in range(4))
    return out


@torch.no_grad()
def exam(net,port,pins,models,frames,before):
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
        values,tok=cell.signals(net,seen)
        sort=cell.inputs(seen,sort=True)
        cache=values[tok]
        z=models["actual"].unfold(cache,tok.ne(0))
        base=torch.stack([cell.old(t,pins) for t in seen])
        all_={"original":base,"disconnected":base+torch.zeros_like(base)}
        for key,obj in models.items():
            step=sort if key=="sorted" else tok
            raw=obj(values[step],step.ne(0))
            all_[key]=base+raw.double()
        assert set(all_)==set(MODES)
        if panel in ("clear","history","extra","extra_history"):
            # Confirm full forward parity on every new calibrated presentation.
            for j,idx in enumerate(index):
                word=seen[j]
                trial,current=compare(net,pins,word,roots[origins[idx]],models["actual"])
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
    return dict(rows=observations,inputs=sources,checks=proofs,summary=totals,decision=task.judge(totals,before))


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
    measured=exam(model,port,pins,actors,frames,reference(h,a,i)[1])
    assert book.checksum(model)==receipt["sha256"]
    record=save_result(p,measured)
    keep(p/"result.json",record)
    if phase=="restart":
        keep(p/"restart.json",repeat(p,record))
    print("WRITEWAYR",phase,a,i,record["decision"][1],flush=True)


if __name__=="__main__":
    start=time.monotonic()
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
    print("WRITEWAYR seconds",time.monotonic()-start,flush=True)
