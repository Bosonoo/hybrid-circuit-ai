"""STAGECRAFT. Rebuild a small writer deterministically. CPU and synthetic text only."""
import sys
import os
from pathlib import Path
from time import monotonic
from shutil import disk_usage
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_fit as parent
import seafold_pack as pack
import seafold_trial as trial
from seafold_wire import read,digest,write,stamp,flat,dump_flat,load_flat

ACTORS=("barebriefbase","bareequalres")
HERE=Path(__file__).resolve().parent
CODE=sorted(set(parent.FILES)|{"stagecraft_fit","seafold_trial","seafold_wire",
           "seafold_pack","seafold_read","book_residual","ribbon_port"})


def folder(h,a,i):
    assert a in ACTORS and i in (1,2,3)
    return h/("v2stagecraft"+a+str(i))


def check(h):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    if disk_usage(h).free<12*2**30:
        raise RuntimeError("storage guard")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def base(h,a,i):
    check(h)
    reader,_,origin=parent.old.inherited(h,a,i,"open")
    net=reader.net.requires_grad_(False)
    net.train()
    layer=parent.selected(net)
    assert parent.COUNTS[a]==sum(p.numel()for p in layer.parameters())
    assert origin["alphabet"]==pack.w.ALPHABET
    return net,layer,origin


def files():
    return {k:digest(HERE/(k+".py"))for k in CODE}


def protocol(net,layer,origin,a,i,meta):
    assert parent.course.frozen()==pack.w.PLAN and parent.world.lock()==pack.w.PROBES
    return dict(actor=a,seed=i,parent=origin,code=files(),targets=meta,planned=pack.w.PLAN,
        probes=pack.w.PROBES,original=flat(net),layer=flat(layer),constant=flat(net,layer),
        total=origin["count"],changed=parent.COUNTS[a],steps=360,ticks=224,batch=16,
        split=60,witness=70,rate=.0003,clip=1.,betas=[.9,.95],decay=.01,framework=str(torch.__version__),
        optimizer="AdamW",device="cpu",threads=1,precision="float32",course="aligned")


def load(h,a,i):
    p=folder(h,a,i)
    net,layer,origin=base(h,a,i)
    cfg=read(p/"settings.json")
    assert cfg==protocol(net,layer,origin,a,i,cfg["targets"])
    result=read(p/"fit.json")
    assert result["method"]==cfg and result["first"]==61 and result["last"]==360
    assert result["source"]==digest(p/"pre.json")
    assert result["updates"][:10]==read(p/"pre.json")["updates"][-10:]
    load_flat(p/"final.f32",layer,cfg["changed"],result["trained"])
    assert flat(net,layer)==cfg["constant"]and flat(net)==result["all"]
    return net.eval().requires_grad_(False),cfg,result


def run(h,a,i,phase):
    start=monotonic()
    assert phase in ("pre","fit","check")
    net,layer,origin=base(h,a,i)
    data,y,_,meta=parent.course.generate(h,i)
    x=torch.from_numpy(data[0]).long()
    y=torch.from_numpy(y).long()
    assert x.shape==y.shape==(360,16,224)
    cfg=protocol(net,layer,origin,a,i,meta)
    p=folder(h,a,i)
    warm=phase=="pre"
    if warm:
        p.mkdir(exist_ok=False)
        write(p/"settings.json",cfg)
    layer.requires_grad_(True)
    opt=torch.optim.AdamW(layer.parameters(),lr=0.,betas=(.9,.95),weight_decay=.01,foreach=False,fused=False)
    initial=net.initial(16)
    if phase=="check":
        out,_=net(x[0,:2,:35],tuple(tuple(t[:2] for t in s)for s in initial))
        assert out.shape==(2,35,4096)and out.isfinite().all()
        print(a,i,cfg["total"],cfg["changed"],stamp(meta),flush=True)
        return
    if warm:
        state=initial
    else:
        assert cfg==read(p/"settings.json")
        state,before=trial.restore(p,cfg,layer,opt,"cpu")
        anchor,checkpoint=before["anchor"],before["checkpoint"]
    first=1 if warm else 61
    last=70 if warm else 360
    log=[]
    times=[]
    ready=monotonic()
    for k in range(first,last+1):
        if k%16==1:check(h)
        t=monotonic()
        state,entry=trial.step(net,layer,opt,x[k-1],y[k-1],state,k)
        times.append(monotonic()-t)
        log.append(entry)
        if k==60:
            anchor=trial.proof(layer,opt,state)
            with (p/"saved.pt").open("xb")as f:
                torch.save(dict(method=cfg,at=60,model=layer.state_dict(),opt=opt.state_dict(),
                                random=torch.random.get_rng_state(),live=state),f)
            checkpoint=digest(p/"saved.pt")
        if k==70:
            witness=trial.proof(layer,opt,state)
            if not warm:
                assert before["witness"]==witness and before["updates"][-10:]==log[:10]
        if k in (1,2,11,60,61,70,120,180,240,300,360):
            print(a,i,phase,k,round(entry["loss"],6),round(monotonic()-start,3),flush=True)
    assert flat(net,layer)==cfg["constant"]and cfg["layer"]!=flat(layer)
    final=flat(layer)if warm else dump_flat(p/"final.f32",layer)
    d=dict(method=cfg,first=first,last=last,anchor=anchor,checkpoint=checkpoint,
           source=digest(p/"settings.json" if warm else p/"pre.json"),
           witness=witness,trained=final,all=flat(net),updates=log,seconds=times,
           ready=ready-start,wall=monotonic()-start)
    write(p/(phase+".json"),d)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
