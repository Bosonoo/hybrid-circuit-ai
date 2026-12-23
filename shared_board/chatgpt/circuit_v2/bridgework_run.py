"""BRIDGEWORK. Local fixed-epoch fits and own-output replay."""
from pathlib import Path
import sys
import os
import io
from time import monotonic
from shutil import disk_usage
from hashlib import sha256
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridgework_cases as c
import bridgework_cell as b
import scriptorium_play as source
import knotwork_run as prior
from towline_run import stamp,read,save,digest

SIGN="d26c7f450d500e7148fcbe7844879bc1103cabee9d74c06522cd372a33a161dd"
READ=16
WRITE=16
HERE=Path(__file__).resolve().parent


def code():
    return {n:digest(HERE/(n+".py"))for n in ("bridgework_cases","bridgework_cell",
            "bridgework_run","scriptorium_play","scriptorium_cell")+prior.SOURCE}


def folder(h,a,i):
    assert i in (1,2,3)and a in c.AUTHORS
    return h/("v2bridgework"+a+str(i))


def load(h,a,i):
    info,train,exam,tok,words,pieces=c.material(h,i)
    assert info["exam"]==SIGN
    arm="gru" if a=="bareequalres" else "recent"
    p=h/("v2knotwork"+str(i))
    cfg=read(p/"settings.json")
    assert cfg["seed"]==i and cfg["training"]==info["first"]
    assert cfg["held"]==prior.HOLD and cfg["alphabet"]==info["vocab"]
    assert cfg["files"]=={n:digest(HERE/(n+".py"))for n in prior.SOURCE}
    archive=p/(arm+".npz")
    log=read(p/(arm+".json"))
    assert log["settings"]==digest(p/"settings.json") and digest(archive)==log["model"]
    small=prior.cell.make(i,arm,len(words))
    prior.restore(archive,small)
    assert stamp(small)==log["learned"]
    reader,_,base=source.inherited(h,a,i,"open")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=b.Circuit(reader.net,small.eval().requires_grad_(False),words,pieces)
    params=sum(v.numel() for v in net.parameters())
    assert params==base["count"]+log["weights"]+2*len(words)+1
    cfg=dict(**info,author=a,parent=base,lexical=arm,origin=digest(p/(arm+".json")),
        fixed=log["learned"],read=READ,write=WRITE,method=code(),arms=list(net.modes),
        batch=c.BATCH,steps=c.STEPS,rate=c.LR,clip=1.,teacher=log["weights"],
        size=params,trainable=sum(v.numel()for v in net.parameters()if v.requires_grad),
        torch=str(torch.__version__))
    assert cfg["trainable"]==263
    return cfg,net,train,exam,tok


def groups(rows,count):
    for j in range(0,len(rows),count):
        yield rows[j:j+count]


def index(x):
    return sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def tests(net,train,tok):
    dialogs=[train[j]for j in range(10)]
    prompts,labels=zip(*dialogs)
    inputs=[c.target(tok,s)for s in labels]
    net.intake(prompts,True)
    # Hidden targets change while the user's actual message stays the same.
    sham=b.Coupling(net.count)
    def issue(pairs):
        return net.generate([s for s,_ in pairs],tok,sham,4)
    one=issue(dialogs)
    two=issue(list(zip(prompts,labels[1:]+labels[:1])))
    assert all(torch.equal(p,q)for k in one for p,q in zip(one[k],two[k]))
    seq=[c.prompt(tok,s)for s in prompts]
    n=max(map(len,seq))
    plain=torch.tensor([[0]*(n-len(s))+s for s in seq])
    raw,prev=net.writer(plain)
    score,ready=net.hear(prompts,tok)
    assert torch.equal(score,raw[:,-1])
    gain,tail,mass=net.branches(ready,sham)
    output=score.repeat(len(net.modes),1)
    y,first,new,state=net.step(output,(tail,mass),0)
    assert torch.equal(y[:len(plain)],raw[:,-1])
    assert torch.equal(first[:len(plain)],one["off"][0][:,0])
    # Stop one piece into generation. Restore every active tensor without rerendering.
    buf=io.BytesIO()
    torch.save((new,state),buf)
    buf.seek(0)
    other=torch.load(buf,weights_only=True)
    normal=net.step(new,state,1)
    recovered=net.step(*other,1)
    torch.testing.assert_close(normal,recovered,rtol=0,atol=0)
    out,raw,y=b.training_logits(net,prompts,inputs,tok)
    f,base,shift,correct,hits,valid=out
    delta=torch.zeros_like(raw).index_add(2,net.spelling.terms,shift[:,:,:-1])
    diff=[]
    for take in (-5.,0.,5.):
        sham.g.bias.fill_(take)
        via=b.risk(sham,*out)
        full=F.cross_entropy((raw+sham(f)[:,:,None]*delta).flatten(0,1),y.flatten(),ignore_index=-1)
        torch.testing.assert_close(via,full,rtol=2.e-6,atol=2.e-6)
        diff.append(float(abs(via-full)))
    return dict(held=len(seq),unchanged=index(score),after=index(normal[0]),difference=diff,
                bare=index(one["off"][0]),letters=index(shift))


def fit(net,train,tok,home,seed):
    start=monotonic()
    blocks=[]
    with torch.no_grad():
        for n,group in enumerate(groups(train,READ)):
            assert disk_usage(home).free>12*2**30
            prompts,labels=zip(*group)
            out,raw,y=b.training_logits(net,prompts,[c.target(tok,s) for s in labels],tok)
            blocks.append(out)
            del raw,y
            if (n+1)in (1,12,36,72):
                print("practice",n+1,round(monotonic()-start,2),flush=True)
    feature,*xs=[torch.cat(q)for q in zip(*blocks,strict=True)]
    del blocks
    cost=monotonic()-start
    flag={}
    for arm in ("learned","shuffle"):
        gate=b.Coupling(net.count)
        opt=torch.optim.Adam(gate.parameters(),lr=c.LR)
        rng=torch.Generator().manual_seed(c.SEED+seed)
        alt=torch.Generator().manual_seed(5000+c.SEED+seed)
        samples=[]
        for epoch in range(10):
            order=torch.randperm(len(feature),generator=rng)
            other=order if arm=="learned"else order[torch.randperm(len(order),generator=alt)]
            for j,k in zip(order.split(c.BATCH),other.split(c.BATCH),strict=True):
                opt.zero_grad(set_to_none=True)
                loss=b.risk(gate,feature[k],*[v[j]for v in xs])
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                samples.append(dict(step=len(samples)+1,loss=round(float(loss.detach()),8),
                    norm=round(float(norm),8),same=int(j.eq(k).sum()),order=index(j),input=index(k)))
        assert len(samples)==c.STEPS
        path=home/(arm+".npz")
        original=stamp(gate)
        prior.archive(path,gate)
        flag[arm]=dict(samples=samples,numerical=original,model=digest(path))
    return flag,cost,monotonic()-start


@torch.no_grad()
def exam_run(net,exam,tok,p,fit,back):
    controls=[]
    for arm in ("learned","shuffle"):
        g=net.pref if arm=="learned"else b.Coupling(net.count)
        archive=p/(arm+".npz")
        assert digest(archive)==fit[arm]["model"]
        prior.restore(archive,g)
        assert stamp(g)==fit[arm]["numerical"]
        controls.append(g)
    results={k:[None]*len(exam) for k in net.modes}
    counter=0
    start=monotonic()
    for writing in (True,False):
        selected=[j for j,r in enumerate(exam)if (r[-1]is None)==writing]
        packs=list(groups(selected,WRITE))
        if back:packs.reverse()
        for key in packs:
            assert disk_usage(p).free>12*2**30
            strings=[exam[j][4]for j in key]
            # All the model receives here is what the owner said. This file
            # schedules a shorter observation window on story turns.
            out=net.generate(strings,tok,controls[1],c.OPEN if writing else c.PERTURN)
            for arm,(ids,gate,lp)in out.items():
                for j,row,a,v in zip(key,ids,gate,lp,strict=True):
                    results[arm][j]=dict(ids=row.tolist(),permission=float(a),prob=index(v))
            counter+=1
            if counter in (1,12,30,60):print("read",counter,round(monotonic()-start,2),flush=True)
    assert all(x is not None for v in results.values() for x in v)
    return results


def run(h,a,i,mode):
    assert mode in ("check","fit","replay")
    assert disk_usage(h).free>13*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    cfg,net,train,exam,tok=load(h,a,i)
    print(a,i,"loaded",cfg["size"],round(monotonic()-start,2),flush=True)
    qa=tests(net,train,tok)
    print("parity",qa["difference"],flush=True)
    if mode=="check":return
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    lock=save(p/"settings.json",cfg)
    proof=save(p/"parity.json",qa)
    if mode=="fit" and not (p/"fit.json").exists():
        pair,seconds,total=fit(net,train,tok,p,i)
        save(p/"fit.json",dict(settings=lock,qa=proof,models=pair,prep=seconds,seconds=total))
    log=read(p/"fit.json")
    assert log["settings"]==lock and log["qa"]==proof
    start=monotonic()
    results=exam_run(net,exam,tok,p,log["models"],mode=="replay")
    time=monotonic()-start
    assert source.checksum(net.writer)==cfg["parent"]["sha256"]
    assert stamp(net.bank)==cfg["fixed"]
    out=dict(fit=digest(p/"fit.json"),results=results)
    path=p/"exam.json"
    if mode=="replay":
        assert read(path)==out
    main=save(path,out)
    if mode=="replay":
        save(p/"replay.json",dict(exam=main,order="back",parity=proof))
    print(a,i,mode,round(time,3),main[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    run(h,sys.argv[2],int(sys.argv[3]),sys.argv[4])
