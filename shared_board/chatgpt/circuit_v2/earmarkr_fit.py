"""EARMARKR. Fit again with the same tape and initialisation. Change only the scaling."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import earmark_fit as old
from earmark_fit import (MODELS,setup,save,read,assign,weights,raw_weights,atomic,proof,sig,
         digest,models,order,SEED,ARMS,UPDATES,Response,SPAN,make,
         update,check,attach,visible,layout,same,codes)
from notepad_cell import STEPS,CHANNELS
from earmarkr_cases import course

LOCK="cddfc3952348c90d50e11ae1bd0018cce8c24922d2fd990a63bbd1859fa58fea"


def normal(signal):
    x=signal-signal.mean(-1,keepdim=True)
    return x/(1.+x.square().mean(-1,keepdim=True)).sqrt()


class Return(Response):
    def forward(self,recent,signal):
        z=self.join(torch.cat((recent,normal(signal)),-1)).tanh()
        return SPAN*self.shift(z).tanh().reshape(-1,STEPS,CHANNELS)


def folder(root,arm,i):
    return root/("v2earmarkr"+arm+str(i))


def start(i):
    setup("cpu",SEED+i)
    net=Return()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.002,foreach=False)
    return net,opt


def settings(h,a,i):
    p=old.folder(h,a,i)
    prev=old.settings(h,a,i)
    assert read(p/"settings.json")==prev
    for key in ARMS:
        assert read(p/"result.json")[key]==sig(check(p,key,prev))
    codes=dict(prev["code"],**{k:digest(Path(__file__).with_name(k+".py")) for k in
                                ("earmarkr_fit","earmarkr_cases")})
    return dict(prev,course=LOCK,scale="rms1",study=sig(prev),base=digest(p/"result.json"),
                tape=digest(p/"practice.json"),code=codes)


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
        practice,_,_,signature=course(h)
        seal=read(old.folder(h,a,i)/'practice.json')['lock']
        assert signature==LOCK and sig(seal)==old.LOCK
        checks=parity(actor,atlas,practice,i)
        tape,record=make(actor,atlas,practice)
        save(p/"practice.json",dict(lock=seal,initial=checks,**record))
        assert digest(p/'practice.json')==cfg['tape']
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
