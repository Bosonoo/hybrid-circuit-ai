"""CAVEAT. Local paired teaching with separate evaluation after all fits are frozen."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from caveat_cases import build,SEED,ALPHABET,sig
from caveat_cell import VERSIONS,Permission,owner,WIDTH,LOW,STEPS
from ribbon_port import SheetAlphabet
from earmark_fit import setup,weights,raw_weights,assign,digest,atomic,save,read,count,proof,codes
from doorway_cell import THRESHOLD

LOCK="e557d87ccdd271e3b024fc9ccad4d395d6bf2154c1a78af066b86e66500a84cf"
BATCH=32
N=2048
UPDATES=1024
STAGES=("lesson","novel","earlier")


def folder(h,i):
    return h/("v2caveat"+str(i))


def order(i):
    g=np.random.default_rng(SEED+i)
    sweeps=BATCH*UPDATES//N
    a=np.stack([g.permutation(N) for _ in range(sweeps)]).astype("<i8")
    assert np.all(np.bincount(a.reshape(-1))==sweeps)
    return torch.from_numpy(a.reshape(UPDATES,BATCH))


def init(kind,i):
    setup("cpu",SEED+i)
    field=Permission(kind)
    opt=torch.optim.AdamW(field.parameters(),lr=.003,betas=(.9,.98),weight_decay=.002,foreach=False)
    return field,opt


def config(h,i):
    alpha=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(alpha)==ALPHABET
    return dict(seed=i,alphabet=ALPHABET,lock=LOCK,threshold=THRESHOLD,width=WIDTH,low=LOW,
         batches=UPDATES,pairs=BATCH,practice=N,order=proof(order(i)),seed_offset=SEED,
         lr=.003,beta1=.9,beta2=.98,decay=.002,clip=1.,engine=str(torch.__version__),
         code={k:digest(Path(__file__).with_name(k+".py")) for k in (
              "caveat_cases","caveat_cell","caveat_fit","wholeword_cell",
              "ribbon_port","galley_cell","doorway_cell")})


def pack(port,cards):
    rows=[owner(port,codes(msg)) for case in cards for msg in case["text"]]
    max_sites=max(len(r) for r in rows)
    batch=torch.zeros(len(rows),max_sites,STEPS,dtype=torch.long)
    for j,row in enumerate(rows):
        batch[j,:len(row)]=row
    return batch.reshape(len(cards),2,max_sites,STEPS)


def tape(h):
    train,extra,earlier,code=build()
    assert code==LOCK and len(train)==N
    alpha=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(alpha)==ALPHABET
    port=SheetAlphabet(alpha)
    return {k:pack(port,rows) for k,rows in zip(STAGES,(train,extra,earlier),strict=True)}


def step(net,opt,tokens,plan,j):
    opt.zero_grad(set_to_none=True)
    batch=tokens[plan].flatten(0,1)
    result=net(batch).reshape(-1,2)
    target=result.new_tensor([1.,0.]).expand_as(result)
    loss=F.binary_cross_entropy_with_logits(result,target)
    assert bool(loss.isfinite())
    loss.backward()
    rate=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    first=float(net.look.weight.grad.norm())
    opt.step()
    with torch.no_grad():
        count=((result.sigmoid()>=THRESHOLD)==target.bool()).all(1).sum()
    return dict(step=j,loss=float(loss.detach()),norm=rate,first=first,paired=int(count),
                parameters=raw_weights(net))


def verify(p,kind,info):
    q=p/kind
    result=read(q/"result.json")
    assert result["kind"]==kind and result["settings"]==sig(info)
    assert result["parameters"]==digest(q/"parameters.f32")
    assert result["history"]==digest(q/"training.json")
    assert result["snapshot"]==digest(q/"restart100.pt")
    assert result["receipt"]==digest(p/"practice.json") and result["updates"]==UPDATES
    return result


def fit(p,kind,cfg,materials):
    dest=p/kind
    dest.mkdir(exist_ok=True)
    if (dest/"result.json").exists():
        return verify(p,kind,cfg)
    started=time.monotonic()
    i=cfg["seed"]
    net,opt=init(kind,i)
    initial=raw_weights(net)
    n=count(net)
    assert n==(10377 if kind=="gru" else 10521)
    plan=order(i)
    source=materials["lesson"]
    values=[]
    backup=dest/"restart100.pt"
    key=sig([cfg,kind])
    for j in range(1,111):
        values.append(step(net,opt,source,plan[j-1],j))
        if j==100 and not backup.exists():
            state=dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                       step=j,key=key)
            atomic(backup,lambda f:torch.save(state,f))
    assert values[0]["first"]>0
    net,opt=init(kind,i)
    data=torch.load(backup,map_location="cpu",weights_only=True)
    assert data["key"]==key and data["step"]==100
    net.load_state_dict(data["model"])
    opt.load_state_dict(data["opt"])
    torch.set_rng_state(data["rng"])
    assert raw_weights(net)==values[99]["parameters"]
    for j in range(101,111):
        assert step(net,opt,source,plan[j-1],j)==values[j-1]
    for j in range(111,UPDATES+1):
        values.append(step(net,opt,source,plan[j-1],j))
        if j%256==0:
            print(i,kind,j,round(values[-1]["loss"],6),flush=True)
    path=dest/"parameters.f32"
    if not path.exists():
        weights(path,net)
    assert raw_weights(net)==digest(path)==values[-1]["parameters"]
    save(dest/"training.json",values)
    save(dest/"result.json",dict(settings=sig(cfg),kind=kind,initial=initial,count=n,
           parameters=digest(path),history=digest(dest/"training.json"),updates=UPDATES,
           receipt=digest(p/"practice.json"),seconds=time.monotonic()-started,
           snapshot=digest(backup),replayed=10,check=sig(values[100:110])))
    return verify(p,kind,cfg)


def restore(h,i,kind="ordered"):
    info=config(h,i)
    p=folder(h,i)
    assert info==read(p/"settings.json")
    assert read(p/"result.json")[kind]==sig(verify(p,kind,info))
    net,_=init(kind,i)
    assign(p/kind/"parameters.f32",net)
    assert raw_weights(net)==digest(p/kind/"parameters.f32")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(net,samples):
    z=torch.cat([net(block.flatten(0,1)).reshape(-1,2) for block in samples.split(32)])
    assert z.shape==samples.shape[:2] and bool(z.isfinite().all())
    return z.sigmoid().tolist()


def run(h,i):
    p=folder(h,i)
    p.mkdir(exist_ok=True)
    info=config(h,i)
    save(p/"settings.json",info)
    data=tape(h)
    save(p/"practice.json",{k:dict(name=k,n=len(v),sites=v.shape[2],proof=proof(v)) for k,v in data.items()})
    receipts={k:sig(fit(p,k,info,data)) for k in VERSIONS}
    save(p/"result.json",receipts)
    for kind in VERSIONS:
        field=restore(h,i,kind)
        rows={k:evaluate(field,v) for k,v in data.items()}
        save(p/kind/"exam.json",dict(base=receipts[kind],scores=rows))
        print(i,kind,[(s,sum(a>=THRESHOLD for a,b in x),sum(b>=THRESHOLD for a,b in x))
                         for s,x in rows.items()],flush=True)
    save(p/"exam.json",{k:digest(p/k/"exam.json") for k in VERSIONS})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h",type=Path)
    parser.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(parser.parse_args()))
