"""One learned return while keeping the rest of the simulated writer frozen."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from surpriser_fit import (MODELS,setup,digest,save,read,assign,weights,raw_weights,atomic,
         count,proof,sig,models,folder as upstream,settings as original,visible,layout)
from notepad_course import codes
from ownvoice_run import same
from earmark_cases import SEED,N,ARMS,UPDATES,BATCH,order,deck
from earmark_cell import Response,attach,WIDTH,SPAN,SCALE,PATHS
from earmark_tape import make,compute

LOCK="4ec0fbc21a810bfbafe3f7210e4681b18dad00abb78d472791b3329600df758e"


def folder(h,a,i):
    return h/("v2earmark"+a+str(i))


def start(i):
    setup("cpu",SEED+i)
    net=Response()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.002,foreach=False)
    return net,opt


def settings(h,a,i):
    p=upstream(h,a,i)
    parent=read(p/"settings.json")
    assert parent==original(h,a,i)
    fit=read(p/"held"/"result.json")
    assert read(p/"result.json")["held"]==sig(fit)
    assert fit["parameters"]==digest(p/"held"/"parameters.f32")
    net,_=start(i)
    return dict(arm=a,seed=i,course=LOCK,earlier=digest(p/"result.json"),parent=fit["parameters"],
           setup=sig(parent),new=count(net),state=0,paths=PATHS,width=WIDTH,cap=SPAN,scale=SCALE,
           plan=proof(torch.from_numpy(order(i))),names=N,initial=raw_weights(net),
           updates=UPDATES,batch=BATCH,rate=.003,beta1=.9,beta2=.98,decay=.002,
           norm=1.,engine=str(torch.__version__),
           code={k:digest(Path(__file__).with_name(k+".py")) for k in (
              "earmark_fit","earmark_cases","earmark_cell","earmark_tape","surpriser_fit",
              "surpriser_cell","surpriser_tape","notepad_cell","notepad_course","ownvoice_run")})


@torch.no_grad()
def parity(actor,bank,course,i):
    initial,_=start(i)
    checks=0
    for link in (False,True):
        new=attach(actor,initial,link)
        for j in (0,37,318,613,701):
            s=t=None
            for u,(msg,_,aim,_) in enumerate(course[j]):
                raw=visible(actor.desk,bank,layout(SEED,j,u),msg,False)
                a,s=actor.net.scan(raw,s,False)
                b,t=new.net.scan(raw,t,False)
                assert torch.equal(a,b) and same(s,t)
                for k in [2,*actor.net.port.encode(codes(aim)),3]:
                    x=torch.tensor([[k]])
                    y,s=actor.net(x,s)
                    z,t=new.net(x,t)
                    assert torch.equal(y,z) and same(s,t)
                    checks+=1
    return dict(checked=checks,error=0.)


def update(net,opt,change,tape,plan,held,j):
    opt.zero_grad(set_to_none=True)
    total,parts=compute(net,change,tape,plan,held)
    assert torch.isfinite(total)
    total.backward()
    norms=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    detail={}
    if j in (1,2,100,110,UPDATES):
        detail={k:float(x.grad.norm()) for k,x in net.named_parameters()}
    opt.step()
    return dict(step=j,total=float(total.detach()),parts=[float(v.detach()) for v in parts],
                norm=norms,detail=detail,weights=raw_weights(net))


def check(root,mode,cfg):
    dest=root/mode
    info=read(dest/"result.json")
    assert info["settings"]==sig([cfg,mode]) and info["steps"]==UPDATES
    assert info["history"]==digest(dest/"training.json")
    assert info["parameters"]==digest(dest/"parameters.f32")
    assert info["course"]==digest(root/"practice.json")
    assert info["state"]==digest(dest/"restart100.pt") and info["replayed"]==10
    return info


def fit(root,cfg,tape,mode,change):
    p=root/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").exists():
        return check(root,mode,cfg)
    i=cfg["seed"]
    t=time.monotonic()
    held=mode=="linked"
    key=sig([cfg,mode])
    plan=torch.from_numpy(order(i))
    net,opt=start(i)
    assert raw_weights(net)==cfg["initial"]
    trail=[]
    file=p/"restart100.pt"
    for j in range(1,111):
        trail.append(update(net,opt,change,tape,plan[j-1],held,j))
        if j==100 and not file.exists():
            state=dict(key=key,step=j,net=net.state_dict(),opt=opt.state_dict(),
                       rng=torch.get_rng_state())
            atomic(file,lambda tmp:torch.save(state,tmp))
    assert trail[0]["detail"]["shift.weight"]>0 and trail[1]["detail"]["join.weight"]>0
    assert trail[0]["detail"]["join.weight"]==0
    first=raw_weights(net)
    net,opt=start(i)
    restart=torch.load(file,weights_only=True,map_location="cpu")
    assert restart["key"]==key and restart["step"]==100
    net.load_state_dict(restart["net"])
    opt.load_state_dict(restart["opt"])
    torch.set_rng_state(restart["rng"])
    assert raw_weights(net)==trail[99]["weights"]
    for j in range(101,111):
        assert update(net,opt,change,tape,plan[j-1],held,j)==trail[j-1]
    assert raw_weights(net)==first
    for j in range(111,UPDATES+1):
        trail.append(update(net,opt,change,tape,plan[j-1],held,j))
        if j%256==0:
            print(mode,i,j,round(trail[-1]["total"],5),round(time.monotonic()-t,1),flush=True)
    save(p/"training.json",trail)
    w=p/"parameters.f32"
    if not w.exists():
        weights(w,net)
    assert raw_weights(net)==digest(w)==trail[-1]["weights"]
    save(p/"result.json",dict(settings=key,parameters=digest(w),history=digest(p/"training.json"),
         state=digest(file),course=digest(root/"practice.json"),steps=UPDATES,
         replayed=10,proof=sig(trail[100:110]),
         seconds=time.monotonic()-t))
    return check(root,mode,cfg)


def run(h,a,i):
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    if not (p/"result.json").is_file():
        group,atlas,_=models(h,a,i)
        actor=group["held"]
        practice,_,seal=deck(h)
        assert sig(seal)==LOCK
        checks=parity(actor,atlas,practice,i)
        tape,record=make(actor,atlas,practice)
        save(p/"practice.json",dict(lock=seal,initial=checks,**record))
        print(a,i,cfg["new"],checks,flush=True)
        stamps=[raw_weights(x) for x in (actor.net.region,actor.net.body,actor.net.change)]
        for mode in ARMS[::1 if i%2 else -1]:
            fit(p,cfg,tape,mode,actor.net.change)
            assert stamps==[raw_weights(x) for x in (actor.net.region,actor.net.body,actor.net.change)]
            for name,t in tape._asdict().items():
                assert proof(t.contiguous())==record["activity"][name]
    results={mode:check(p,mode,cfg) for mode in ARMS}
    save(p/"result.json",{k:sig(r) for k,r in results.items()})


def actors(h,a,i):
    p=folder(h,a,i)
    cfg=settings(h,a,i)
    assert read(p/"settings.json")==cfg
    receipt=read(p/"result.json")
    group,atlas,_=models(h,a,i)
    actor=group["held"]
    versions=dict(parent=actor)
    for key in ARMS:
        result=check(p,key,cfg)
        assert sig(result)==receipt[key]
        field,_=start(i)
        assign(p/key/"parameters.f32",field)
        assert raw_weights(field)==result["parameters"]
        versions[key]=attach(actor,field,key=="linked")
        if key=="linked":
            versions["cut"]=attach(actor,field,False)
    return versions,atlas,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.arm,args.seed)
