"""WAYMARK. Paired object practice with a controlled interruption during training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import make,count
from book_train import arc,assign,atomic,store,digest,weights,setup,signature
from book_stream import CODE,ANSWER
from galley_tune import FAMILIES as PARENTS,fresh as original,compare
from waymark_lessons import STEPS,BATCH,TICKS,OFFSET

FAMILIES=dict(PARENTS,washbase="rivet")
FILES=("waymark_tune","waymark_lessons","galley_tune","galley_lessons","book_cell","book_scan",
       "book_train","book_stream","book_rivet","book_pledge","book_residual","book_control","book_affix")
CHECK=(100,400,800,1200)


def family(arm):
    return "rivetbase" if arm=="washbase" else arm


def fresh(root,arm,i):
    return original(root,family(arm),i)


def cost(logits,packed):
    targets=packed[:,1:].long()
    per=F.cross_entropy(logits.flatten(0,1).float(),(targets&CODE).flatten(),reduction="none")
    per=per.reshape_as(targets)
    active=(targets&ANSWER)!=0
    def subset(a,b,c,d):
        mask=active[a:b,c:d]
        return (mask*per[a:b,c:d]).sum()/mask.sum().clamp_min(1)
    first=subset(0,8,0,OFFSET-1)
    follow=subset(0,8,OFFSET-1,TICKS)
    short=subset(8,12,0,TICKS)
    wide=subset(12,BATCH,0,TICKS)
    return .5*follow+.1*first+.2*short+.2*wide,follow,wide


def interrupt(state,k):
    assert len(state)==7 and state[-1][0].shape==(BATCH,6144)
    m=torch.arange(BATCH,device=state[0][0].device)
    off=((m<8)&((m//2)%2==k%2))[:,None]
    short=tuple(tuple(z.masked_fill(off,0.) for z in row) for row in state[:-1])
    return short+(state[-1],)


def teach(net,x,arm,k):
    # Same forward split in all controls, including the matching RIVET.
    # Masked rows never include the generic or earlier-skill replay.
    u=(x[:,:-1]&CODE).long()
    a,state=net(u[:,:OFFSET])
    if arm=="washbase":
        state=interrupt(state,k)
    b,_=net(u[:,OFFSET:],state)
    return torch.cat((a,b),1)


def readpack(root,seed):
    folder=root/("v2waymarkdata"+str(seed))
    info=json.loads((folder/"settings.json").read_bytes())
    f=folder/"stream.u16"
    assert info["overlap"]==0 and info["seed"]==seed and info["sha256"]==digest(f)
    for key,name in (("maker","waymark_lessons"),("script","waymark_pack")):
        assert info[key]==digest(Path(__file__).with_name(name+".py"))
    data=np.fromfile(f,dtype="<u2").reshape(STEPS,BATCH,TICKS+1)
    assert np.all((data[:,:8,OFFSET-1]&CODE)==3) and np.all(data[:,:8,OFFSET]==1)
    return torch.from_numpy(data.astype(np.int32)),info


def fit(root,arm,i,device="cpu",restart=False,through=STEPS):
    setup(device,i)
    context=fresh(root,arm,i)
    old,cfg,last=context
    data,recipes=readpack(root,i)
    assert cfg["alphabet"]==recipes["alphabet"]
    tag=arm+str(i)
    out=root/("v2waymarktune"+tag)
    net=make(cfg["kind"],cfg["size"],False)
    assert count(net)==cfg["count"]
    assign(old,net)
    assert compare(net)==last["sha256"]
    net.train().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,betas=(.9,.95),weight_decay=.08,foreach=False)
    base=dict(kind=cfg["kind"],seed=i,count=count(net),size=cfg["size"],data=recipes["sha256"],
              batch=BATCH,length=TICKS,updates=STEPS,group=arm,origin=last["sha256"],
              source_updates=last["through"],source_data=cfg["data"],alphabet=cfg["alphabet"],
              code={f:digest(Path(__file__).with_name(f+".py")) for f in FILES},
              device=device,optimizer="AdamW",betas=[.9,.95],decay=.08,warm=60,
              peak=.0002,clip=1.,follow=.5,first=.1,short=.2,replay=.2,offset=OFFSET,
              wash=arm=='washbase',parent=family(arm),precision="float32",engine=str(torch.__version__))
    seal=signature(base)
    start=time.monotonic()
    prior=0.
    first=0
    if restart:
        assert not (out/"result.json").exists()
        assert json.loads((out/"settings.json").read_bytes())==base
    else:
        out.mkdir()
        store(out/"settings.json",base)
    def restore(k):
        snap=torch.load(out/f"u{k:04}.pt",map_location="cpu",weights_only=True)
        assert snap["settings"]==seal and snap["step"]==k
        net.load_state_dict(snap["net"])
        opt.load_state_dict(snap["opt"])
        torch.set_rng_state(snap["rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(snap["accelerator"])
        assert compare(net)==snap["sha256"]
        return snap["stats"],snap["elapsed"]
    stats=[]
    if restart:
        first=max(t for t in CHECK if (out/f"u{t:04}.pt").is_file())
        stats,prior=restore(first)
        assert first<=through
    def elapsed():
        return prior+time.monotonic()-start
    def save(k):
        checkpoint=dict(settings=seal,step=k,net=net.state_dict(),opt=opt.state_dict(),
                        rng=torch.get_rng_state(),sha256=compare(net),stats=stats,elapsed=elapsed())
        if device=="cuda":
            checkpoint["accelerator"]=torch.cuda.get_rng_state()
        atomic(out/f"u{k:04}.pt",lambda f:torch.save(checkpoint,f))
    def update(k):
        x=data[k-1].to(device)
        opt.zero_grad(set_to_none=True)
        lr=arc(k,STEPS,.0002,60)
        opt.param_groups[0]["lr"]=lr
        vals=teach(net,x,arm,k)
        objective,lesson,practice=cost(vals,x)
        objective.backward()
        scale=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        a=vals.detach().argmax(-1)
        correct=((a==(x[:,1:]&CODE))&((x[:,1:]&ANSWER)!=0)).sum().item()
        summary=(float(objective.detach()),float(lesson.detach()),float(practice.detach()),float(scale),int(correct))
        assert np.isfinite(summary).all()
        return summary,a.cpu().numpy().astype("<u2").tobytes()
    def restart_proof():
        before=[update(k) for k in range(101,111)]
        reference=compare(net)
        restore(100)
        after=[update(k) for k in range(101,111)]
        assert before==after and reference==compare(net)
        doc=dict(same=True,steps=10,decisions=10*BATCH*TICKS,sha256=reference,
                 trace=sha256(b"".join(v for _,v in before)).hexdigest(),
                 start=101,end=110,duplicate_updates=10)
        proof=out/"proof.json"
        if proof.exists():
            assert json.loads(proof.read_bytes())==doc
        else:
            store(proof,doc)
        return [row for row,_ in after]
    assert through in CHECK
    k=first
    while k<through:
        if time.monotonic()-start>=4200:
            raise TimeoutError("local cutoff, resume the latest checkpoint")
        if k==100:
            stats.extend(restart_proof())
            k=110
        else:
            k+=1
            stats.append(update(k)[0])
        if k in CHECK:
            save(k)
        if k in (1,10,50,110) or k%100==0:
            print(tag,k,round(elapsed(),2),*[round(q,4) for q in np.mean(stats[-100:],axis=0)[:4]],flush=True)
    if k!=STEPS:
        return
    assert len(stats)==STEPS
    proof=json.loads((out/"proof.json").read_bytes())
    assert proof["same"]
    file=out/"parameters.f32"
    if not file.exists():
        weights(file,net)
    assert digest(file)==compare(net)
    blocks=[]
    for ix in range(0,STEPS,100):
        a=np.array(stats[ix:ix+100])
        blocks.append(dict(first=ix+1,last=ix+100,loss=float(a[:,0].mean()),follow=float(a[:,1].mean()),
                           prior=float(a[:,2].mean()),grad=float(a[:,3].mean()),maxgrad=float(a[:,3].max()),
                           matches=int(a[:,4].sum()),answers=int(((data[ix:ix+100,:,1:]&ANSWER)>0).sum())))
    store(out/"result.json",dict(config=base,hash=seal,proof=proof,sha256=compare(net),
                                 stats=blocks,rows=STEPS*BATCH,updates=k,seconds=elapsed()))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=tuple(FAMILIES))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--through",type=int,choices=CHECK,default=STEPS)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=cli.parse_args()
    fit(a.root,a.family,a.seed,a.device,a.resume,a.through)
