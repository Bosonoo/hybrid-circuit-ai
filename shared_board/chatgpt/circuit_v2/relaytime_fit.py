"""RELAYTIME. Train a single shared stop probability, once per bank."""
from pathlib import Path
from time import perf_counter
from shutil import disk_usage
from hashlib import sha256
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytime_cases as c
import relaytime_cell as m
import bridgework_run as prior
from bridgework_run import index,read,save,digest,stamp,groups

ROOT=Path(__file__).resolve().parent
BANKS=("timed","blind")
SEAL="60324dbd7cf25f9f4b86bd7de6f9a68bebb27fba1eefc7155e1d6b91cc508633"


def folder(h,i):
    assert i in (1,2,3)
    return h/f"v2relaytime{i}"


def room(h):
    assert disk_usage(h).free>17*2**30


def config(h,i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    room(h)
    torch.manual_seed(c.SEED+i)
    p=folder(h,i)
    rows=c.deck()
    assert c.signature(rows)==SEAL
    course,words,inputs,wanted=c.practice(h,i)
    before=h/f"v2knotwork{i}"
    source=read(before/"settings.json")
    lesson=read(before/"recent.json")
    assert source["files"]=={k:digest(ROOT/(k+".py")) for k in prior.prior.SOURCE}
    assert source["training"]==c.signature(course) and source["alphabet"]==c.signature(words)
    assert lesson["settings"]==digest(before/"settings.json")
    original=before/"recent.npz"
    assert digest(original)==lesson["model"]
    bank=prior.prior.cell.make(i,"recent",len(words))
    prior.prior.restore(original,bank)
    bank.eval().requires_grad_(False)
    assert stamp(bank)==lesson["learned"]
    method=prior.code()
    for x in ("relaytime_cases","relaytime_cell","relaytime_fit","relaytime_run"):
        method[x]=digest(ROOT/(x+".py"))
    cfg=dict(method=method,seed=i,corpus=source["training"],practice=len(inputs),
           distinct=len(set(inputs)),inputs=c.signature(inputs),targets=c.signature(wanted),
           bank=stamp(bank),source=digest(before/"recent.json"),vocab=source["alphabet"],
           held=SEAL,questions=len(rows),passes=c.DEPTH,batch=c.BATCH,rate=c.LR,epochs=c.EPOCHS,
           penalty=c.COST,clip=1.,maximum=16.,trial=c.SEED+i,software=str(torch.__version__),
           weights=sum(v.numel()for v in m.Stop().parameters()))
    return p,cfg,bank,words,inputs,wanted


def station(bank,table,texts):
    x,r=c.b.previous.expose(texts,table)
    return bank.hear(torch.from_numpy(x)),torch.from_numpy(r)


@torch.no_grad()
def prepare(bank,words,inputs,wanted):
    table={w:j for j,w in enumerate(words)}
    costs=[]
    trace=[]
    for ids in groups(list(range(len(inputs))),c.BATCH):
        s,r=station(bank,table,[inputs[k]for k in ids])
        v=s.clone()
        a,z=m.trajectory(bank,s,r)
        assert torch.equal(s,v)
        assert torch.equal(a[:,0],bank.select(s,r,True))
        assert torch.equal(a[:,1],bank.select(s,r,False))
        target=torch.tensor([wanted[j]for j in ids])
        loss=-a.log_softmax(2).gather(2,target[:,None,None].expand(-1,c.DEPTH,1)).squeeze(2)
        costs.append(loss.clamp_max(16))
        trace.append(z)
    return torch.cat(trace),torch.cat(costs)


def checks(x,y):
    torch.manual_seed(c.SEED)
    gate=m.Stop()
    p=gate(x[:10])
    u=y[:10]
    zeros=torch.zeros_like(p)
    torch.testing.assert_close(m.risk(zeros,u),u[:,-1].mean()+c.DEPTH*c.COST)
    torch.testing.assert_close(m.risk(zeros+1,u),u[:,0].mean()+c.COST)
    mass=torch.cumprod(torch.cat([1.+zeros[:,:1],1.-p[:,:-1]],1),1)
    weight=mass*torch.cat([p[:,:-1],1.+zeros[:,:1]],1)
    torch.testing.assert_close(weight.sum(1),torch.ones(len(u)))
    expectation=(weight*(u+torch.arange(1,c.DEPTH+1)[None]*c.COST)).sum(1).mean()
    loss=m.risk(p,u)
    torch.testing.assert_close(loss,expectation)
    g,h=[torch.autograd.grad(z,p,retain_graph=True)[0] for z in (expectation,loss)]
    torch.testing.assert_close(g,h)
    alt=x[:10].clone()
    alt[:,1:]=torch.flip(alt[:,1:],(0,1))
    assert torch.equal(p[:,0],gate(alt)[:,0])
    keep=m.Stop(True)
    other=x[:10].clone()
    other[:,:,:16]=other[:,:,:16].roll(1,0)
    assert torch.equal(keep(x[:10]),keep(other))
    return dict(risk=float((loss-expectation).detach().abs()),derivative=float((g-h).abs().max()),
                shape=list(x.shape),horizon=c.DEPTH,features=index(x),losses=index(y))


def learn(p,i,x,y,name):
    torch.manual_seed(c.SEED+i)
    rng=torch.Generator().manual_seed(c.SEED+300+i)
    gate=m.Stop(name=="blind")
    start=stamp(gate)
    opt=torch.optim.Adam(gate.parameters(),lr=c.LR)
    rows=[]
    for e in range(c.EPOCHS):
        for idx in torch.randperm(len(x),generator=rng).split(c.BATCH):
            opt.zero_grad(set_to_none=True)
            stop=gate(x[idx])
            loss=m.risk(stop,y[idx])
            loss.backward()
            size=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rows.append(dict(step=len(rows)+1,loss=float(loss.detach()),norm=float(size),
                            passes=int(m.position(stop.detach()).sum()),order=index(idx)))
    file=p/(name+".npz")
    prior.prior.archive(file,gate)
    assert len(rows)==432
    with torch.no_grad():
        n=m.position(gate(x))
    print(i,name,"updates",len(rows),"practice cycles",int(n.sum()),flush=True)
    return dict(initial=start,learned=stamp(gate),model=digest(file),steps=rows,
                counts=torch.bincount(n,minlength=c.DEPTH+1)[1:].tolist())


def restore(p):
    a=read(p/"fit.json")
    assert a["settings"]==digest(p/"settings.json")
    gates={}
    for name in BANKS:
        path=p/(name+".npz")
        log=a["arms"][name]
        assert digest(path)==log["model"]
        g=m.Stop(name=="blind")
        prior.prior.restore(path,g)
        assert stamp(g)==log["learned"]
        gates[name]=g.eval().requires_grad_(False)
    return gates


def run(h,i,phase):
    t=perf_counter()
    p,cfg,bank,words,inputs,targets=config(h,i)
    assert phase in ("check","fit","restore")
    x,y=prepare(bank,words,inputs,targets)
    proof=checks(x,y)
    print(i,phase,"trace",proof["shape"],proof["risk"],proof["derivative"],cfg["weights"],flush=True)
    if phase=="check":return
    p.mkdir(exist_ok=True)
    setup=save(p/"settings.json",cfg)
    if phase=="fit" and not (p/"fit.json").is_file():
        models={name:learn(p,i,x,y,name) for name in BANKS}
        assert len({k["initial"]for k in models.values()})==1
        save(p/"fit.json",dict(settings=setup,proof=proof,arms=models,seconds=perf_counter()-t))
    if phase=="restore":
        assert read(p/"fit.json")["proof"]==proof
        gates=restore(p)
        audit={}
        for name,g in gates.items():
            z=m.position(g(x))
            total=0
            for ids in reversed(list(groups(list(range(len(x))),c.BATCH))):
                s,r=station(bank,{w:j for j,w in enumerate(words)},[inputs[k] for k in ids])
                value,n=m.until(bank,s,r,g)
                assert torch.equal(n,z[ids])
                drive,_=m.trajectory(bank,s,r)
                torch.testing.assert_close(value,drive[torch.arange(len(n)),n-1],rtol=2e-5,atol=1e-5)
                total+=int(n.sum())
            audit[name]=dict(total=total,calls=len(z),order=index(z))
        save(p/"restore.json",dict(fit=digest(p/"fit.json"),audit=audit))
        print(i,"restored",len(x),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    run(h,int(sys.argv[2]),sys.argv[3])
