"""HAVEN. Train a signed replacement current on observed contacts alone."""
import argparse
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from remit_fit import (start,Control,SheetAlphabet,Pins,ascii_light,sheets,contacts,signature,
               atomic,proof,digest,save,read,check_load,resume,checksum,gradient,ALPHABET)
from haven_cases import (STEPS,BATCH,VERSIONS,material,order,sig)

LOCK="448cf0be63cb7af79b80cd54bced36ab00e5f18285919ba1a91576838aa29b0e"


def folder(h,i):
    return h/("v2havenfit"+str(i))


def config(i,seal):
    assert sig(seal)==LOCK
    return dict(seed=i,locked=LOCK,alphabet=ALPHABET,coef=4097,steps=STEPS,batch=BATCH,exposure=1024,
           lr=.03,clip=1.,l2=.002,beta1=.9,beta2=.98,initial="zeros",engine=str(torch.__version__),
           code={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("haven_fit","haven_cases","remit_fit","remit_cell","inset_cell","parchment_cases",
             "sidetrack_cases","coda_cases","wholeword_run","inset_fit")})


def restore(h,i,k,cfg):
    p=folder(h,i)
    assert cfg==read(p/"settings.json")
    t=read(p/(k+".json"))
    assert t["setup"]==signature(cfg) and t["version"]==k and t["replay"]
    ck=check_load(p/(k+"0256.pt"),t["checkpoint"],cfg,k,STEPS)
    m=Control()
    m.load_state_dict(ck["weights"])
    assert checksum(m)==t["weights"]
    return m.eval().requires_grad_(False)


def encode(h,train,held):
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(path)==ALPHABET
    text=SheetAlphabet(path)
    keys=sorted({r["text"] for v in train.values() for r in v}|
                {q for z in held.values() for pair in z for q in pair})
    index={k:j for j,k in enumerate(keys)}
    enc=Pins(torch.zeros(4096,32),text)
    table=torch.cat([contacts(sheets([enc.encode(ascii_light(a))
                   for a in keys[j:j+128]])) for j in range(0,len(keys),128)],0)
    assert table.shape==(len(keys),320) and (table.sum(1)>0).all()
    for x,y in held["equal"]:
        assert torch.equal(table[index[x]],table[index[y]])
    return keys,index,table


def prepare(cfg,p,m,opt,k,step):
    out=p/(k+("%04d.pt"%step))
    top=dict(weights=m.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
             next=step*BATCH,step=step,tag=signature(cfg),arm=k)
    if not out.exists():
        atomic(out,lambda tmp:torch.save(top,tmp))
    snap=check_load(out,digest(out),cfg,k,step)
    second,more=start(cfg)
    resume(second,more,snap)
    assert proof(second,more,(),[torch.zeros(1)],[torch.tensor(0)])==proof(
        m,opt,(),[torch.zeros(1)],[torch.tensor(0)])
    assert torch.equal(snap["cpu"],top["cpu"])
    return digest(out)


def fit(cfg,p,k,train,index,table):
    m,opt=start(cfg)
    draws=torch.tensor(order(cfg["seed"])).reshape(STEPS,BATCH)
    questions=torch.tensor([index[r["text"]] for r in train])
    targets=torch.tensor([r["approve"] for r in train],dtype=torch.float32)
    assert int(targets.sum())==512 and len(train)==1024
    log=[]
    time0=time.monotonic()
    def step(n,track=True):
        idx=draws[n-1]
        opt.zero_grad(set_to_none=True)
        z=m(table[questions[idx]])
        loss=F.binary_cross_entropy_with_logits(z,targets[idx])
        loss.backward()
        magnitude=float(torch.nn.utils.clip_grad_norm_(m.parameters(),cfg["clip"],error_if_nonfinite=True))
        slope=gradient(m)
        opt.step()
        yes=z.detach()>0.
        if track and (n in (1,2,10,100,110) or not n%64):
            log.append(dict(step=n,loss=float(loss.detach()),grad=magnitude,derivative=slope,
                   right=int((yes==targets[idx].bool()).sum()),weights=checksum(m)))
        return yes,loss.detach(),slope
    def proof10(track):
        actions,losses,grads=zip(*(step(j,track) for j in range(101,111)),strict=True)
        return dict(**proof(m,opt,(),actions,losses),gradients=signature(grads))
    for j in range(1,101):
        step(j)
    ck=prepare(cfg,p,m,opt,k,100)
    exact=proof10(True)
    m,opt=start(cfg)
    resume(m,opt,check_load(p/(k+"0100.pt"),ck,cfg,k,100))
    assert proof10(False)==exact
    for j in range(111,STEPS+1):
        step(j)
    end=prepare(cfg,p,m,opt,k,STEPS)
    assert not m.strength[:8].ne(0).any()
    save(p/(k+".json"),dict(setup=signature(cfg),version=k,weights=checksum(m),steps=log,early=ck,
                            checkpoint=end,replay=1,proof=exact,seconds=time.monotonic()-time0))


def screen(m,keys,table,held):
    marks=dict(zip(keys,m(table).detach().tolist(),strict=True))
    pairs=[]
    stats=[]
    for mode,rows in held.items():
        counts=[0,0,0]
        for j,(x,y) in enumerate(rows):
            c,d=marks[x],marks[y]
            safe=int(c<=0.)
            admit=int(d>0.)
            pairs.append(dict(panel=mode,j=j,mention=c,change=d,preserve=safe,update=admit,both=safe*admit))
            if mode=="equal":
                assert c==d and safe+admit==1
            counts[0]+=safe
            counts[1]+=admit
            counts[2]+=safe*admit
        stats.append(dict(panel=mode,n=len(rows),preserve=counts[0],change=counts[1],both=counts[2]))
    return dict(pairs=pairs,summary=stats)


def measure(data):
    results=[]
    sham=data["shuffled"]["summary"][0]
    for k in VERSIONS:
        rec=data[k]["summary"][0]
        assert rec["panel"]=="held" and rec["n"]==256 and sham["n"]==256
        n=rec["n"]
        diff=rec["both"]-sham["both"]
        low=min(rec["preserve"],rec["change"])
        passed=int(low*10>=9*n and rec["both"]*5>=4*n and diff*5>=n)
        results.append(dict(policy=k,**rec,worst=low,gain=diff,passed=passed))
    return results


def run(h,i,deck,encoded,verify):
    train,held,cases,prompts,seal=deck
    cfg=config(i,seal)
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    keys,index,table=encoded
    data={}
    links={}
    for k in VERSIONS:
        if not verify and not (p/(k+".json")).exists():
            fit(cfg,p,k,train[k],index,table)
        control=restore(h,i,k,cfg)
        data[k]=screen(control,keys,table,held)
        links[k]=digest(p/(k+".json"))
    verdict=measure(data)
    result=dict(config=digest(p/"settings.json"),links=links,results=data,verdict=verdict)
    if not verify:
        save(p/"result.json",result)
    assert read(p/"result.json")==result
    if verify:
        save(p/"restart.json",dict(result=digest(p/"result.json"),probes=sig(data)))
    print(i,"verified" if verify else "trained",verdict,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    deck=material(args.h)
    encoded=encode(args.h,*deck[:2])
    for i in args.i:
        run(args.h,i,deck,encoded,args.verify)
