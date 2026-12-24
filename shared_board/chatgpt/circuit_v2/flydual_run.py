"""FLYDUAL. Compatibility, exposure, training and subsequent cold recovery."""
from pathlib import Path
import json,sys,time,shutil
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydual_cell as c
from flydual_cell import d
import flyshutter_run as vault
from flyloop_exam import seal
import flyloop_run as lib

N=768
HOLD=("slots","tied")


def place(h,i):
    assert i in (1,2,3)
    return h/f"v2flydual{i}"


def site(h,i,k,a):
    assert k in c.KINDS and a in c.ARMS
    return place(h,i)/k/a


def code():
    return {**{n:seal(Path(__file__).with_name(n+".py").read_bytes())for n in
          ("flydual_cases","flydual_cell","flydual_run","flytale_cases","flytale_cell",
           "flyvault_cases","flyloop_run","flyloop_exam")},"holder":vault.code()}


def free(h):
    assert shutil.disk_usage(h).free>=17*1024**3


def init(i,k,a):
    net=c.Reader(i,k,a)
    opt=torch.optim.Adam(net.parameters(),lr=.006,foreach=False)
    return net,opt


def ideal(block):
    x,w,key,ask,_,_=block
    return w,key.clamp_min(0),ask>=0,ask.clamp_min(0)


def cut(x,k):
    # After both declarations, within the first exchange.
    t=(x[:,0]==d.IDX["."]).nonzero().flatten()
    return int(t[k])+3


@torch.no_grad()
def compat(reader,holder,batch):
    x=batch[0]
    y,pos,trace,evt,z=c.scan(reader,holder,x)
    assert all(u.isfinite().all() for u in (trace,*z))
    assert not evt[2][x==0].any() and not evt[0][x==0][...,:15].any()
    altered=(x,*[torch.zeros_like(v)for v in batch[1:]])
    assert any(not torch.equal(v,b)for v,b in zip(batch,altered,strict=True))
    copy=c.scan(reader,holder,altered[0])
    assert all(torch.equal(a,b)for a,b in zip((y,pos,trace,*evt,*z),(*copy[:3],*copy[3],*copy[4]),strict=True))
    t=cut(x,1)
    future=x.clone()
    future[t:]=future[t:].roll(1,1)
    early=c.scan(reader,holder,future)
    assert torch.equal(y[:t],early[0][:t])and torch.equal(trace[:t],early[2][:t])
    s=trace[t-1].clone()
    end=c.scan(reader,holder,x[t:],s)
    assert torch.equal(y[t:],end[0])and torch.equal(pos[t:],end[1])
    err=(trace[t:]-end[2]).abs().max().item()
    assert err<=3e-6
    by=[]
    state=None
    for u in x:
        yes=c.scan(reader,holder,u[None],state)
        state=yes[2][0]
        by.append(state)
    gap=(trace-torch.stack(by)).abs().max().item()
    assert gap<=3e-6
    return dict(cut=t,err=err,gap=gap,start=seal(trace[t-1]),end=seal(trace[-1]),
                future=seal(future),labels=seal(*altered[1:]),actions=seal(y,pos,*evt))


def check(h,i):
    start=time.monotonic()
    root=place(h,i)
    root.mkdir(exist_ok=True)
    probe=d.practice(i,1)
    assert d.BATCH==24
    seen={}
    for panel in d.PANELS:
        seen[panel]=[]
        for group in range(d.GROUPS):
            cases=d.held(panel,group)
            seen[panel].append(seal(*cases))
    assert len(set(q for row in seen.values()for q in row))==d.GROUPS*len(d.PANELS)
    series=d.held("spaced",0)
    holders={k:vault.load(h,i,k)for k in HOLD}
    table=[]
    for k in c.KINDS:
        origin=set()
        for a in c.ARMS:
            model,opt=init(i,k,a)
            origin.add(lib.digest(model))
            checks={field:compat(model,b[0],series)for field,b in holders.items()}
            trial=step(model,opt,i,1)
            assert trial["stream"]==seal(*probe)
            assert trial["norm"]>0 and trial["early"]>0 and trial["late"]>0
            table.append(dict(reader=k,arm=a,begin=list(origin)[0],net=trial["net"],n=model.n,
                         dim=model.width,loss=trial["loss"],early=trial["early"],late=trial["late"],checks=checks))
        assert len(origin)==1
    counts=[c.count(s,k)for k,s in zip(c.KINDS,(c.RC,c.GRU),strict=True)]
    assert min(counts)>=.93*max(counts)
    for m,p,s in holders.values():assert lib.digest(m)==p["last"]
    data=dict(seed=i,schedule=seen,proofs=table,stream=seal(*probe),code=code(),
              parents={k:b[2]for k,b in holders.items()})
    lib.save(root/"check.json",dict(proof=data,seconds=time.monotonic()-start))
    print("FLYDUAL",i,"checks",counts,max(v["checks"]["slots"]["gap"]for v in table),
          round(time.monotonic()-start,2),flush=True)


def step(model,opt,i,j):
    x,w,key,ask,_,_=batch=d.practice(i,j)
    opt.zero_grad(set_to_none=True)
    z,_=model.flow(x)
    terms=c.loss(x,w,key,ask,z)
    loss=terms.sum()
    loss.backward()
    first,last=model.trace.weight.grad.chunk(2,0)
    early,late=first.norm().item(),last.norm().item()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,stream=seal(*batch),observation=seal(x),ticks=x.numel(),active=int((x!=0).sum()),
         events=int((x==d.IDX["."]).sum()),asks=int((ask>=0).sum()),loss=loss.item(),
         norm=norm.item(),early=early,late=late,net=lib.digest(model))


def read(p):return json.loads(p.read_bytes())


def fit(h,i,k,a,again):
    t=time.monotonic()
    path=site(h,i,k,a)
    path.mkdir(parents=True,exist_ok=True)
    chk=place(h,i)/"check.json"
    ref=read(chk)["proof"]
    assert ref["seed"]==i and ref["code"]==code()
    test=next(x for x in ref["proofs"]if (x["arm"],x["reader"])==(a,k))
    model,opt=init(i,k,a)
    assert lib.digest(model)==test["begin"]
    spec=dict(seed=i,reader=k,arm=a,check=seal(chk.read_bytes()),steps=N,initial=test["begin"],
              n=model.n,width=model.width,code=code())
    mid,final=path/"cut.pt",path/"final.pt"
    if not again:
        assert not (path/"fit.json").exists()
        rows=[]
        for j in range(1,N+1):
            trial=step(model,opt,i,j)
            if j==1:assert trial["net"]==test["net"]and trial["stream"]==ref["stream"]
            rows.append(trial)
            if j==100:
                if not mid.exists():
                    with mid.open("xb")as file:torch.save(lib.state(model,opt),file)
                old=torch.load(mid,weights_only=True)["net"]
                assert all(torch.equal(v,old[q])for q,v in model.state_dict().items())
            if j in (1,100,110,256,512,N):
                free(h)
                print("dual",i,k,a,j,round(trial["loss"],6),round(time.monotonic()-t,2),flush=True)
        if not final.exists():
            with final.open("xb")as file:torch.save(model.state_dict(),file)
        model.load_state_dict(torch.load(final,weights_only=True))
        assert lib.digest(model)==rows[-1]["net"]
        p=dict(**spec,weights=seal(final.read_bytes()),cut=seal(mid.read_bytes()),last=rows[-1]["net"],
               trace=seal(json.dumps(rows,sort_keys=True).encode()))
        lib.save(path/"fit.json",dict(proof=p,trace=rows,seconds=time.monotonic()-t))
    else:
        data=read(path/"fit.json")
        p,rows=data["proof"],data["trace"]
        assert p.items()>=spec.items()and seal(mid.read_bytes())==p["cut"]
        assert seal(json.dumps(rows,sort_keys=True).encode())==p["trace"]
        lib.install(model,opt,torch.load(mid,weights_only=True))
        assert lib.digest(model)==rows[99]["net"]
        assert [step(model,opt,i,j)for j in range(101,111)]==rows[100:110]
        assert seal(final.read_bytes())==p["weights"]
        model.load_state_dict(torch.load(final,weights_only=True))
        assert lib.digest(model)==p["last"]
        lib.save(path/"repeat.json",dict(proof=p,verified=10,seconds=time.monotonic()-t))
        print("dual replay",i,k,a,N,round(time.monotonic()-t,2),flush=True)


def load(h,i,k,a):
    path=site(h,i,k,a)
    p,q=[read(path/(n+".json"))["proof"]for n in ("fit","repeat")]
    assert p==q and (p["seed"],p["reader"],p["arm"])==(i,k,a)
    assert p["code"]==code() and seal((place(h,i)/"check.json").read_bytes())==p["check"]
    model,_=init(i,k,a)
    assert p["initial"]==lib.digest(model)and seal((path/"final.pt").read_bytes())==p["weights"]
    model.load_state_dict(torch.load(path/"final.pt",weights_only=True))
    assert lib.digest(model)==p["last"]
    return model.eval(),p


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h,i,task=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    free(h)
    if task=="check":check(h,i)
    else:
        assert task in ("fit","repeat")
        fit(h,i,*sys.argv[4:],task=="repeat")
