"""POLARITY. Compare both decisions with common exposure and strict prefix replay."""
from pathlib import Path
import argparse
import sys
import time
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from remit_fit import (setup,atomic,digest,count,proof,SheetAlphabet,Pins,ascii_light,sheets,
                       ALPHABET,check_load,read,save,resume,checksum,gradient)
from polarity_cases import (design,TASKS,VERSIONS,signature,COUNT,STEPS,BATCH,schedule)
from polarity_cell import (Polarity,contacts,TIMES,LIMIT)
from polarity_measure import measure,summary


LOCK="d5407718e77e802da55964b90faf3815a9f61d9461eee6a79340a998e79c57b1"


def folder(h,i):
    return h/("v2polarityfit"+str(i))


def config(i,stamp):
    assert signature(stamp)==LOCK
    return dict(seed=i,locked=LOCK,alphabet=ALPHABET,coef=4096*14+8,
            gru=4096*14+3*8*(14+8+2)+18,steps=STEPS,batch=BATCH,exposure=COUNT,
            lr=.01,l2=.002,beta1=.90,beta2=.98,clip=1.,limit=LIMIT,
            rates=list(TIMES),initial=.04,engine=str(torch.__version__),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in
                 ("polarity_fit","polarity_cell","polarity_cases","polarity_measure",
                  "remit_fit","remit_cases","haven_cases","inset_cell","inset_fit",
                  "book_train","ribbon_port","pinmap_cases","parchment_cases")})


def start(cfg,k):
    setup("cpu",cfg["seed"])
    m=Polarity(k)
    assert count(m)==cfg["gru" if k=="gru" else "coef"]
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],betas=(cfg["beta1"],cfg["beta2"]),
                          weight_decay=cfg["l2"],foreach=False)
    return m,opt


def restore(h,i,k,cfg):
    p=folder(h,i)
    assert cfg==read(p/"settings.json")
    t=read(p/(k+".json"))
    assert t["setup"]==signature(cfg) and t["version"]==k and t["replay"]
    ck=check_load(p/(k+"1280.pt"),t["checkpoint"],cfg,k,STEPS)
    m,_=start(cfg,k)
    m.load_state_dict(ck["weights"])
    assert checksum(m)==t["weights"]
    return m.eval().requires_grad_(False)


def encode(h,items):
    practice,swap,held,probes,extras,_=items
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(path)==ALPHABET
    keys=sorted({r[0] for r in practice}|set(extras))
    index={line:j for j,line in enumerate(keys)}
    pins=Pins(torch.zeros(4096,32),SheetAlphabet(path))
    chunks=[contacts(sheets([pins.encode(ascii_light(s)) for s in keys[j:j+128]]))
                  for j in range(0,len(keys),128)]
    table=torch.cat(chunks)
    assert table.shape==(len(keys),LIMIT) and table.sum(1).gt(0).all()
    assert not ({tuple(table[index[r[0]]].tolist()) for r in practice}&
              {tuple(table[index[x]].tolist()) for x in extras})
    for mode,(side,variants) in held.items():
        for a,b in variants:
            left=table[index[a]]
            right=table[index[b]]
            if mode not in ("source","edits"):
                assert torch.equal(left.sort().values,right.sort().values)
                assert not torch.equal(left,right)
    return keys,index,table


def prepare(cfg,p,m,opt,k,step):
    out=p/(k+("%04d.pt"%step))
    top=dict(weights=m.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
             next=step*BATCH,step=step,tag=signature(cfg),arm=k)
    if not out.exists():
        atomic(out,lambda tmp:torch.save(top,tmp))
    snap=check_load(out,digest(out),cfg,k,step)
    second,more=start(cfg,k)
    resume(second,more,snap)
    assert proof(second,more,(),[torch.zeros(1)],[torch.tensor(0)])==proof(
        m,opt,(),[torch.zeros(1)],[torch.tensor(0)])
    assert torch.equal(snap["cpu"],top["cpu"])
    return digest(out)


def fit(cfg,p,k,train,index,table):
    m,opt=start(cfg,k)
    order=torch.tensor(schedule(cfg["seed"])).reshape(STEPS,BATCH)
    questions=torch.tensor([index[r[0]] for r in train])
    targets=torch.tensor([r[2] for r in train],dtype=torch.float32)
    present=torch.tensor([r[3] for r in train],dtype=torch.float32)
    which=torch.tensor([r[1] for r in train])
    assert int(present.sum())==COUNT-384
    log=[]
    time0=time.monotonic()
    def step(n,track=True):
        idx=order[n-1]
        opt.zero_grad(set_to_none=True)
        z=m(table[questions[idx]])[torch.arange(BATCH),which[idx]]
        visible=present[idx]
        err=F.binary_cross_entropy_with_logits(z,targets[idx],reduction="none")
        loss=(err*visible).sum()/visible.sum().clamp_min(1.)
        loss.backward()
        magnitude=float(torch.nn.utils.clip_grad_norm_(m.parameters(),cfg["clip"],error_if_nonfinite=True))
        slope=gradient(m)
        opt.step()
        yes=(z.detach()>0.) & (visible>0)
        if track and (n in (1,2,10,100,110) or not n%64):
            log.append(dict(step=n,loss=float(loss.detach()),grad=magnitude,derivative=slope,
                   visible=int(visible.sum()),right=int(((yes==targets[idx].bool())&(visible>0)).sum()),weights=checksum(m)))
        return yes,loss.detach(),slope
    def proof10(track):
        actions,losses,grads=zip(*(step(j,track) for j in range(101,111)),strict=True)
        return dict(**proof(m,opt,(),actions,losses),gradients=signature(grads))
    for j in range(1,101):
        step(j)
    ck=prepare(cfg,p,m,opt,k,100)
    exact=proof10(True)
    m,opt=start(cfg,k)
    resume(m,opt,check_load(p/(k+"0100.pt"),ck,cfg,k,100))
    assert proof10(False)==exact
    for j in range(111,STEPS+1):
        step(j)
    end=prepare(cfg,p,m,opt,k,STEPS)
    assert not m.wires.weight[:8].ne(0).any()
    save(p/(k+".json"),dict(setup=signature(cfg),version=k,weights=checksum(m),steps=log,early=ck,
                            checkpoint=end,replay=1,proof=exact,seconds=time.monotonic()-time0))


@torch.inference_mode()
def screen(m,items,data):
    keys,index,table=data
    wanted=items[-2]
    contacts=table[torch.tensor([index[w] for w in wanted])]
    zs=[]
    errors=[]
    for chunk in contacts.split(128):
        z=m(chunk)
        assert torch.isfinite(z).all()
        if m.kind!="gru":
            y=m.serial(chunk)
            errors.append(float((z-y).abs().max()))
            assert torch.equal(z>0,y>0) and torch.allclose(z,y,atol=3e-5,rtol=1e-5)
        zs.extend(z.tolist())
    return measure(dict(zip(wanted,zs,strict=True)),items[2],items[3],m.kind,
                   max(errors,default=-1.0),len(keys),int(table.gt(0).sum(1).max()))


def execute(h,i,items,data,verify=False):
    cfg=config(i,items[-1])
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    results={}
    links={}
    for k in VERSIONS:
        if not verify and not (p/(k+".json")).exists():
            fit(cfg,p,k,items[int(k=="shuffled")],data[1],data[2])
        field=restore(h,i,k,cfg)
        results[k]=screen(field,items,data)
        links[k]=digest(p/(k+".json"))
        print(i,k,[(s["panel"],s["both"]) for s in results[k]["panels"]],flush=True)
    verdict=summary(results)
    record=dict(setup=digest(p/"settings.json"),results=results,links=links,verdict=verdict)
    if not verify:
        save(p/"result.json",record)
    assert read(p/"result.json")==record
    if verify:
        save(p/"restart.json",dict(result=digest(p/"result.json"),versions=list(VERSIONS)))
    print(i,"verified" if verify else "fitted",verdict,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    inputs=design(args.h)
    data=encode(args.h,inputs)
    print(len(data[0]),data[2].shape,flush=True)
    for i in args.i:
        execute(args.h,i,inputs,data,args.verify)
