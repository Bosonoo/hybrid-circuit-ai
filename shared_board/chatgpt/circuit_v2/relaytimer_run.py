"""RELAYTIMER. One reader, stopped causally before opening vocabulary competition."""
from pathlib import Path
from time import perf_counter
import sys
import os
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytimer_cases as c
import relaytime_fit as earlier
from relaytime_fit import m,prior,stamp,save,read,digest,index,groups,room
import knotwork_run as word

SEAL="10446b5741b8fdb90e261d9335d88fdb1351550ab76e0a1c156da88df2334a31"
N=24


def place(h,i):return h/f"v2relaytimer{i}"


def code():
    return {**prior.code(),**{k:digest(Path(__file__).with_name(k+".py"))
        for k in ("relaytime_cases","relaytime_cell","relaytime_fit","relaytimer_cases","relaytimer_run")}}


def prepare(h,i):
    room(h)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(c.SEED+i)
    words,train,deck=c.data(h,i)
    assert c.SIGN(deck)==SEAL and c.PENALTY==m.COST
    base=h/f"v2knotwork{i}"
    p=earlier.folder(h,i)
    episode=read(p/"settings.json")
    assert read(p/"restore.json")["fit"]==digest(p/"fit.json")
    assert episode["vocab"]==c.SIGN(words)and episode["source"]==digest(base/"recent.json")
    for k,v in episode["method"].items():assert digest(Path(__file__).with_name(k+".py"))==v
    setting=read(base/"settings.json")
    assert setting["files"]=={k:code()[k]for k in word.SOURCE}
    assert read(base/"restart.json")["result"]==digest(base/"result.json")
    data,order,spells=word.c.contacts(h,i)
    assert words==order and setting["training"]==c.SIGN(data)
    letter=word.cell.Letters(torch.from_numpy(spells))
    sources={}
    for name in ("gru","recent"):
        log=read(base/(name+".json"))
        assert log["settings"]==digest(base/"settings.json")
        assert log["model"]==digest(base/(name+".npz"))
        sources[name]=digest(base/(name+".json"))
        assert read(base/"result.json")[name]==sources[name]
    cfg=dict(seed=i,method=code(),root=c.SEED+i,examples=c.SIZE,batch=c.BATCH,
           epochs=c.EPOCHS,steps=c.STEPS,rate=c.LR,gate=c.GATE,penalty=c.PENALTY,cap=16,
           clip=1.,framework=str(torch.__version__),depth=m.DEPTH,earlier=sources,
           control=digest(p/"restore.json"),test=SEAL,alphabet=c.SIGN(words),letters=index(letter.words),
           size=len(deck),practice=c.SIGN(train),order=c.SIGN(list(c.orders(i))))
    return cfg,words,letter,train,deck


def start(h,i,a):
    style="gru"if a=="gru"else "recent"
    src=h/f"v2knotwork{i}"
    bank=word.cell.make(i,style,131)
    word.restore(src/(style+".npz"),bank)
    assert stamp(bank)==read(src/(style+".json"))["learned"]
    torch.manual_seed(c.SEED+500+i)
    modules={"bank":bank}
    if a=="before":modules["gate"]=earlier.restore(earlier.folder(h,i))["timed"]
    elif a in ("timed","blind"):modules["gate"]=m.Stop(a=="blind")
    return nn.ModuleDict(modules)


def expose(inputs,words):
    x,r=word.c.expose(inputs,{w:j for j,w in enumerate(words)})
    return torch.from_numpy(x),torch.from_numpy(r)


def cost(net,x,r,y):
    bank=net["bank"]
    memory=bank.hear(x)
    if "gate"not in net:
        drive=bank.read(memory)if isinstance(bank,word.cell.Plain)else bank.select(memory,r)
        return F.cross_entropy(drive,y,reduction="none").clamp_max(16).mean()
    path,view=m.trajectory(bank,memory,r)
    loss=-path.log_softmax(2).gather(2,y[:,None,None].expand(-1,m.DEPTH,1)).squeeze(2)
    p=net["gate"](view.detach())
    return m.risk(p,loss.clamp_max(16))


def optimizer(net):
    parts=[dict(params=net["bank"].parameters(),lr=c.LR)]
    if "gate"in net:parts.append(dict(params=net["gate"].parameters(),lr=c.GATE))
    return torch.optim.Adam(parts)


def learn(net,opt,x,r,y):
    opt.zero_grad(set_to_none=True)
    loss=cost(net,x,r,y)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    d=0. if "gate"not in net else sum(float(v.grad.abs().sum())for v in net["gate"].parameters())
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),stop=d)


def check(h,i,words,letter,train,deck):
    import copy
    x,r=expose([z[0]for z in train[:c.BATCH]],words)
    y=torch.tensor([z[1]for z in train[:c.BATCH]])
    for a in c.ARMS:
        net=start(h,i,a)
        b=net["bank"]
        s=b.initial(len(x))
        for z in x.unbind(1):s=b.advance(s,z)
        assert torch.equal(s,b.hear(x))
        if "gate"in net:
            drive,z=m.trajectory(b,s,r)
            assert torch.equal(b.select(s,r),drive[:,1])
            early,n=m.until(b,s,r,net["gate"])
            assert torch.equal(n,m.position(net["gate"](z)))
            torch.testing.assert_close(drive[torch.arange(len(x)),n-1],early,atol=2.e-5,rtol=2.e-5)
        if a!="before":
            opt=optimizer(net)
            first=learn(net,opt,x,r,y)
            hold=copy.deepcopy((net.state_dict(),opt.state_dict()))
            ref=learn(net,opt,x,r,y)
            alt=start(h,i,a)
            opt2=optimizer(alt)
            alt.load_state_dict(hold[0],strict=True)
            opt2.load_state_dict(hold[1])
            assert learn(alt,opt2,x,r,y)==ref and stamp(alt)==stamp(net)
            assert first["norm"]>0 and ("gate"not in net or first["stop"]>0)
        print("restore",i,a,word.cell.count(net),b.size,flush=True)
    x,r=expose([z[-2]for z in deck[:48]],words)
    assert not torch.equal(x.sum(1),x.sum(1)[:1].expand_as(x.sum(1)))
    assert torch.equal(x.sum(1).view(8,2,3,-1)[:,0],x.sum(1).view(8,2,3,-1)[:,1])
    for j in range(3):assert len(set(tuple(v)for v in x[j::3].sum(1).tolist()))==1
    print("matched, restored and causal",i,flush=True)


def fit(h,i,a,setting,words,train):
    p=place(h,i)
    path=p/(a+".json")
    if path.is_file():
        assert read(path)["settings"]==setting and read(path)["model"]==digest(p/(a+".npz"))
        return
    start_time=perf_counter()
    net=start(h,i,a)
    old=stamp(net)
    steps=[]
    if a!="before":
        opt=optimizer(net)
        inputs,y=zip(*train)
        data,near=expose(inputs,words)
        target=torch.tensor(y)
        for k,idx in enumerate(c.orders(i),1):
            info=learn(net,opt,data[idx],near[idx],target[idx])
            steps.append(dict(step=k,korder=c.SIGN(idx)[:20],**info))
            if k%c.STEPS==0 or k%360==0:
                room(h)
                print("trained",i,a,k,round(info["loss"],4),round(perf_counter()-start_time,2),flush=True)
    assert (old==stamp(net))==(a=="before")
    file=p/(a+".npz")
    word.archive(file,net)
    record=dict(settings=setting,seed=i,arm=a,before=old,initial=stamp(start(h,i,a)["bank"]),
            final=stamp(net),weights=word.cell.count(net),active=net["bank"].size,
            model=digest(file),timing=perf_counter()-start_time,steps=steps)
    save(path,record)


def current(net,x,r,method):
    b=net["bank"]
    s=b.hear(x)
    if method=="pooled":
        s=torch.cat((s[:,:1],s[:,:1].transpose(1,2)*s[:,:1]),1)
    if method=="gru":
        return b.read(s)[:,None],torch.ones(len(r),dtype=torch.long),0.,0.
    if method=="fixed":
        return b.select(s,r)[:,None],torch.ones(len(r),dtype=torch.long),0.,0.
    before=s.clone()
    t=perf_counter()
    actual,n=m.until(b,s,r,net["gate"])
    elapsed=perf_counter()-t
    path,f=m.trajectory(b,s,r)
    assert torch.equal(before,s) and torch.equal(n,m.position(net["gate"](f)))
    delta=float((path[torch.arange(len(n)),n-1]-actual).abs().max())
    assert delta<1.e-4
    return path,n,elapsed,delta


@torch.inference_mode()
def evaluate(h,i,a,mode,words,letter,deck):
    p=place(h,i)
    arm="timed"if a=="pooled"else a
    rec=read(p/(arm+".json"))
    src=p/(arm+".npz")
    assert digest(src)==rec["model"]and rec["settings"]==digest(p/"settings.json")
    net=start(h,i,arm)
    word.restore(src,net)
    assert stamp(net)==rec["final"]
    net.eval().requires_grad_(False)
    called=discrepancy=0.
    out=[None]*len(deck)
    rev=mode=="replay"
    blocks=list(groups(list(range(len(deck))),N))
    t=perf_counter()
    for idx in reversed(blocks)if rev else blocks:
        x,r=expose([deck[j][-2]for j in idx],words)
        path,n,s,err=current(net,x,r,a)
        called+=s
        discrepancy=max(discrepancy,err)
        count=path.size(1)
        take=path[torch.arange(len(n)),n-1]
        # Neutral writer. Greedy spelling remains free at every piece.
        drive=path if a=="timed"else take[:,None]
        pred,tie,_,_=letter.decode(drive.flatten(0,1))
        pred=pred.reshape(len(n),-1,12)
        tie=tie.reshape(len(n),-1)
        if count>1:
            fast,calls=m.until(net["bank"],net["bank"].hear(x) if a!="pooled"else pooled(net["bank"],x),
                               r,net["gate"])
            gold=letter.decode(fast)
            assert torch.equal(calls,n)
            loc=n-1 if a=="timed"else torch.zeros_like(n)
            assert torch.equal(pred[torch.arange(len(n)),loc],gold[0]) and torch.equal(tie[torch.arange(len(n)),loc],gold[1])
        for k,j in enumerate(idx):
            d=0 if a=="gru"else 2 if a=="fixed"else int(n[k])
            out[j]=dict(d=d,issued=pred[k].tolist(),ties=tie[k].tolist())
    assert stamp(net)==rec["final"] and all(v is not None for v in out)
    result=dict(seed=i,arm=a,settings=rec["settings"],weights=digest(p/(arm+".json")),rows=out)
    old=p/(a+"_exam.json")
    score=dict(seconds=perf_counter()-t,causal=called,largest=discrepancy)
    if rev:
        assert read(old)["proof"]==result
        save(p/(a+"_replay.json"),dict(exam=digest(old),signature=c.SIGN(result),**score))
    elif old.is_file():assert read(old)["proof"]==result
    else:save(old,dict(proof=result,**score))
    print(i,a,mode,len(out),round(score["seconds"],2),discrepancy,flush=True)


def pooled(bank,x):
    s=bank.hear(x)
    return torch.cat((s[:,:1],s[:,:1].transpose(1,2)*s[:,:1]),1)


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    cfg,words,letter,train,deck=prepare(h,i)
    if phase=="check":return check(h,i,words,letter,train,deck)
    assert phase in ("fit","exam","replay")
    p=place(h,i)
    p.mkdir(exist_ok=True)
    seal=save(p/"settings.json",cfg)
    for a in c.ARMS+(()if phase=="fit"else("pooled",)):
        room(h)
        if phase=="fit":fit(h,i,a,seal,words,train)
        elif not(p/(a+"_"+phase+".json")).exists():evaluate(h,i,a,phase,words,letter,deck)
        else:
            ev=p/(a+"_exam.json")
            assert read(ev)["proof"]["settings"]==seal
            if phase=="replay":assert read(p/(a+"_replay.json"))["exam"]==digest(ev)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
