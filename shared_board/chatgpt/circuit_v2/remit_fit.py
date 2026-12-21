"""REMIT. Learn one shared read-enable contact per seed. Never write any document."""
import argparse
from pathlib import Path
import hashlib
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import setup,atomic,proof,count,digest
from longview_audit import ALPHABET
from ribbon_port import SheetAlphabet
from inset_cell import Pins,ascii_light,sheets
from inset_fit import read,check_load,resume,checksum
from wholeword_run import save
from remit_cases import VERSIONS,COUNT,STEPS,BATCH,schedule,forms,all_cases,signature
from remit_cell import Control,contacts
from remit_measure import evaluate,summarize

LOCK="883121ad697e4fb4ec87de23859c648e3e789d58993d723669b07ace01bd2413"


def folder(h,i):
    return h/("v2remitfit"+str(i))


def settings(i,stamp):
    assert signature(stamp)==LOCK
    return dict(seed=i,locked=LOCK,alphabet=ALPHABET,coef=4097,steps=STEPS,batch=BATCH,training=COUNT,
          lr=.03,clip=1.,l2=.002,beta1=.9,beta2=.98,initial="zeros",engine=str(torch.__version__),
          code={f:digest(Path(__file__).with_name(f+".py")) for f in
                     ("remit_cases","remit_fit","remit_cell","remit_measure","inset_cell","ribbon_port",
                      "galley_cell","insetr_cases","inset_cases","pinmap_cases","book_train")})


def start(cfg):
    setup("cpu",cfg["seed"])
    m=Control()
    assert count(m)==cfg["coef"]
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],betas=(cfg["beta1"],cfg["beta2"]),
                          weight_decay=cfg["l2"],foreach=False)
    return m,opt


def restore(h,i,k,cfg=None):
    p=folder(h,i)
    meta=read(p/"settings.json")
    if cfg is not None:
        assert meta==cfg
    t=read(p/(k+".json"))
    assert t["setup"]==signature(meta) and t["version"]==k and t["replay"]
    ck=check_load(p/(k+"0768.pt"),t["checkpoint"],meta,k,STEPS)
    m=Control()
    m.load_state_dict(ck["weights"])
    assert checksum(m)==t["weights"]
    return m.eval().requires_grad_(False)


def material(h,train,held):
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(path)==ALPHABET
    v=SheetAlphabet(path)
    # Only the piece IDs are used. Check that the same contact step
    # works without loading or training any parent embedding.
    encoder=Pins(torch.zeros(4096,32),v)
    keys=sorted({r["text"] for a in train.values() for r in a}|
                {x for z in held.values() for pair in z for x in pair}|{q[-1] for q in forms()})
    items=[contacts(sheets([encoder.encode(ascii_light(q)) for q in keys[j:j+128]]))
           for j in range(0,len(keys),128)]
    table=torch.cat(items,0)
    assert ((table>0).sum(-1)>0).all()
    index={name:j for j,name in enumerate(keys)}
    for x,y in held["equal"]:
        assert torch.equal(table[index[x]],table[index[y]])
    return keys,index,table


def gradient(m):
    d=hashlib.sha256()
    for p in m.parameters():
        d.update(p.grad.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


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
    order=torch.tensor(schedule(cfg["seed"])).reshape(STEPS,BATCH)
    questions=torch.tensor([index[r["text"]] for r in train])
    targets=torch.tensor([r["approve"] for r in train],dtype=torch.float32)
    present=torch.tensor([r["present"] for r in train],dtype=torch.float32)
    assert int(targets.sum())==2688 and int(present.sum())==3712
    log=[]
    time0=time.monotonic()
    def step(n,track=True):
        idx=order[n-1]
        opt.zero_grad(set_to_none=True)
        z=m(table[questions[idx]])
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
    z=m(table).detach().tolist()
    return evaluate(dict(zip(keys,z,strict=True)),held,forms())


def run(h,i,verify=False):
    train,held,stamp=all_cases()
    cfg=settings(i,stamp)
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    keys,index,table=material(h,train,held)
    data={}
    links={}
    for k in VERSIONS:
        if not verify and not (p/(k+".json")).exists():
            fit(cfg,p,k,train[k],index,table)
        field=restore(h,i,k,cfg)
        data[k]=screen(field,keys,table,held)
        links[k]=digest(p/(k+".json"))
    rows=summarize(data)
    report=dict(config=digest(p/"settings.json"),links=links,results=data,verdict=rows)
    if not verify:
        save(p/"result.json",report)
    assert read(p/"result.json")==report
    if verify:
        save(p/"restart.json",dict(result=digest(p/"result.json"),checks=len(data)))
    print(i,"verified" if verify else "trained",[(x["version"],x["both"],x["positive"],
        x["negative"],x["weakest"]) for x in rows],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    for i in args.i:
        run(args.h,i,args.verify)
