"""SURPRISER. Local matched training and restart. Parent networks stay frozen."""
import argparse
import copy
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_fit import (restore,MODELS,setup,digest,save,read,assign,weights,raw_weights,
                      atomic,count,proof,sig,Retina,SEAL,material)
from surpriser_cell import Competition,Reply,ARMS,WIDTH,PATHS,SPAN,WAIT
from surpriser_cases import SEED,N,order,practice,BATCH,STEPS
from surpriser_tape import make,compute
from notepad_course import visible
from notepad_cases import layout

LOCK="f8b3c00b3ce42b31c32cce43bc532e91445c62b22cc7d51732c11f57a00e9dac"
TOL=.00005


def folder(h,a,i):
    return h/("v2surpriser"+a+str(i))


def settings(h,a,i):
    base=h/("v2coda"+a+str(i))
    prior=read(base/"settings.json")
    check=read(base/"paper"/"result.json")
    assert prior["seal"]==SEAL and check["setup"]==sig([prior,"paper"])
    assert check["trained"]==digest(base/"paper"/"parameters.f32")
    net,_=start(i)
    return dict(arm=a,seed=i,course=LOCK,parent=check["trained"],original=sig(check),
           reminder=sig(prior),new=count(net),extra=PATHS,hidden=WIDTH,span=SPAN,scale=WAIT,
           plan=proof(torch.from_numpy(order(i))),names=N,initial=raw_weights(net),
           updates=STEPS,batch=BATCH,rate=.003,beta1=.9,beta2=.98,decay=.002,
           norm=1.,word_penalty=.3,wait_penalty=.025,tolerance=TOL,engine=str(torch.__version__),
           code={k:digest(Path(__file__).with_name(k+".py")) for k in (
               "surpriser_cell","surpriser_cases","surpriser_tape","surpriser_fit",
               "coda_fit","coda_cases","notepad_course","notepad_cell","wholeword_cell")})


def start(i):
    setup("cpu",SEED+i)
    net=Competition()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),
                          weight_decay=.002,foreach=False)
    return net,opt


def change(actor,net,held):
    shell=copy.copy(actor.desk)
    orig=actor.net
    shell.net=Reply(orig.body,orig.region,orig.port,net,held)
    shell.net.eval().requires_grad_(False)
    return Retina(shell,True)


@torch.no_grad()
def parity(actor,bank,practice0,i):
    # Replay previous lessons with a no-change layer. The old actor
    # determines every returned symbol in this comparison.
    net,_=start(i)
    delta=0.
    n=0
    for hold in (True,False):
        new=change(actor,net,hold)
        for j in (0,11,37,114,154,421):
            msg=practice0[j][0][0]
            mask=actor.net.port.mask
            raw=visible(actor.desk,bank,layout(SEED,j,0),msg,False)
            a,s=actor.net.scan(raw,None,False)
            b,t=new.net.scan(raw,None,False)
            assert torch.equal(a,b) and torch.equal(s[-1][1],t[-1][1])
            x=torch.tensor([[2]])
            for _ in range(12):
                y,s=actor.net(x,s)
                z,t=new.net(x,t)
                delta=max(delta,float((y-z).abs().max()))
                k=int(y[0,0].masked_fill(~mask,-torch.inf).argmax())
                assert k==int(z[0,0].masked_fill(~mask,-torch.inf).argmax())
                n+=1
                if k==3:
                    break
                x=torch.tensor([[k]])
    assert delta<TOL
    return dict(error=delta,checked=n)


def update(net,opt,tape,plan,held,j):
    opt.zero_grad(set_to_none=True)
    word,wait,parts=compute(net,tape,plan,held)
    total=word+wait
    assert torch.isfinite(total)
    total.backward()
    groups=[list(net.pause.parameters()),[p for n,p in net.named_parameters() if not n.startswith("pause.")]]
    norms=[float(torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)) for p in groups]
    detail={}
    if j in (1,2,100,110,STEPS):
        detail={k:float(x.grad.norm()) for k,x in net.named_parameters()}
    opt.step()
    return dict(step=j,total=float(total.detach()),parts=[float(v.detach()) for v in parts],
            norms=norms,detail=detail,weights=raw_weights(net),wait=raw_weights(net.pause))


def check(root,mode,cfg):
    dest=root/mode
    info=read(dest/"result.json")
    assert info["settings"]==sig([cfg,mode]) and info["steps"]==STEPS
    assert info["history"]==digest(dest/"training.json")
    assert info["parameters"]==digest(dest/"parameters.f32")
    assert info["course"]==digest(root/"practice.json")
    assert info["state"]==digest(dest/"restart100.pt") and info["replayed"]==10
    return info


def fit(root,cfg,tape,mode):
    p=root/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").exists():
        return check(root,mode,cfg)
    i=cfg["seed"]
    t=time.monotonic()
    held=mode=="held"
    key=sig([cfg,mode])
    plan=torch.from_numpy(order(i))
    net,opt=start(i)
    assert raw_weights(net)==cfg["initial"]
    trail=[]
    file=p/"restart100.pt"
    for j in range(1,111):
        trail.append(update(net,opt,tape,plan[j-1],held,j))
        if j==100 and not file.exists():
            state=dict(key=key,step=j,net=net.state_dict(),opt=opt.state_dict(),
                       rng=torch.get_rng_state())
            atomic(file,lambda tmp:torch.save(state,tmp))
    assert trail[0]["detail"]["bend.weight"]>0 and trail[1]["detail"]["lift.weight"]>0
    assert trail[0]["detail"]["pause.weight"]>0
    first=raw_weights(net)
    net,opt=start(i)
    restart=torch.load(file,weights_only=True,map_location="cpu")
    assert restart["key"]==key and restart["step"]==100
    net.load_state_dict(restart["net"])
    opt.load_state_dict(restart["opt"])
    torch.set_rng_state(restart["rng"])
    assert raw_weights(net)==trail[99]["weights"]
    for j in range(101,111):
        assert update(net,opt,tape,plan[j-1],held,j)==trail[j-1]
    assert raw_weights(net)==first
    for j in range(111,STEPS+1):
        trail.append(update(net,opt,tape,plan[j-1],held,j))
        if j%256==0:
            print(mode,i,j,round(trail[-1]["total"],5),round(time.monotonic()-t,1),flush=True)
    save(p/"training.json",trail)
    w=p/"parameters.f32"
    if not w.exists():
        weights(w,net)
    assert raw_weights(net)==digest(w)==trail[-1]["weights"]
    save(p/"result.json",dict(settings=key,parameters=digest(w),history=digest(p/"training.json"),
         state=digest(file),course=digest(root/"practice.json"),steps=STEPS,
         replayed=10,proof=sig(trail[100:110]),wait=sig([x["wait"] for x in trail]),
         seconds=time.monotonic()-t))
    return check(root,mode,cfg)


def run(h,a,i):
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    if not (p/"result.json").is_file():
        _,actor,bank,_,_,_,_=restore(h,a,i,"paper")
        _,original,_,_=material(h)
        practice0,answers,seal=practice(h,original["paper"])
        assert sig(seal)==LOCK
        before=parity(actor,bank,practice0,i)
        tape,record=make(actor,bank,practice0,answers)
        save(p/"practice.json",dict(lock=seal,initial=before,**record))
        print(a,i,cfg["new"],before,flush=True)
        for mode in ARMS[::1 if i%2 else -1]:
            fit(p,cfg,tape,mode)
            assert raw_weights(actor.net.region)==cfg["parent"]
            for name,t in tape._asdict().items():
                assert proof(t)==record["activity"][name]
    results={mode:check(p,mode,cfg) for mode in ARMS}
    assert len({r["wait"] for r in results.values()})==1
    save(p/"result.json",{k:sig(r) for k,r in results.items()})


def models(h,a,i):
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    assert cfg==read(p/"settings.json")
    received=read(p/"result.json")
    _,actor,bank,_,_,_,_=restore(h,a,i,"paper")
    writers=dict(parent=actor)
    for mode in ARMS:
        meta=check(p,mode,cfg)
        assert received[mode]==sig(meta)
        net,_=start(i)
        assign(p/mode/"parameters.f32",net)
        assert raw_weights(net)==meta["parameters"]
        writers[mode]=change(actor,net,mode=="held")
        if mode=="held":
            writers["ablated"]=change(actor,net,False)
    return writers,bank,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.arm,args.seed)
