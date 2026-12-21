"""CODAR. A learned set of phrase currents driven from every possible stop."""
import argparse
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_fit import (CodaRegion,DeskRegion,STEPS,restore as absolute,ARMS,MODELS,raw_weights,
     SEED,sig,setup,previous,read,save,digest,checked,config as old_config,tapes,parity,link,
     location as control_address,RATE,BETAS,WD,schedule,learn,atomic,assign,weights,proof,UPDATES)
from codar_cases import material

SEAL="6dbe54d23612bd029f7ce6d534303faf735fcdf4890e892d2a8f56b6a18d3dfe"
SLOPE=16.


def relative(base,v,mix,signal,delay,causal):
    # Index candidates by absolute output position and relative phrase lag.
    start=torch.softmax(SLOPE*(base*signal).mean(-1),-1)
    route=start[:,delay]*causal
    weights=route*mix.transpose(1,2)
    return base+(torch.bmm(weights,v)-weights.sum(-1,keepdim=True)*base)


class Relative(CodaRegion):
    def __init__(self):
        super().__init__()
        i=torch.arange(STEPS)
        lag=i[:,None]-i[None,:]
        self.register_buffer("delay",lag.clamp_min(0),persistent=False)
        self.register_buffer("causal",lag.ge(0),persistent=False)

    def update(self,z,hold,delta,obs,s):
        a,m=DeskRegion.update(self,z,hold,delta,obs,s)
        v=self.phrase(m.recent).reshape_as(m.read).tanh()
        mix=self.mix(m.recent).tanh().unsqueeze(-1)
        reply=relative(m.read,v,mix,self.alphabet[3],self.delay,self.causal)
        return a,m._replace(read=reply)


def new_region(parent,i):
    setup("cpu",SEED+i)
    r=Relative()
    missing,extra=r.load_state_dict(parent.state_dict(),strict=False)
    assert not extra and set(missing)=={"phrase.weight","phrase.bias","mix.weight","mix.bias"}
    return r


def location(h,arm,i):
    return h/("v2codar"+arm+str(i))


def prepare(h,arm,i):
    _,actor,bank,old,_=previous(h,arm,i)
    tests,course,prior,stamp=material(h)
    assert sig(stamp)==SEAL
    cfg=old_config(actor.net.region,arm,i,old)
    earlier=read(control_address(h,arm,i)/"settings.json")
    assert earlier==cfg
    cfg.update(control=sig(earlier),seal=SEAL,slope=SLOPE)
    cfg["code"].update({k:digest(Path(__file__).with_name(k+".py"))
                        for k in ("codar_fit","codar_cases")})
    out=location(h,arm,i)
    out.mkdir(exist_ok=True)
    save(out/"settings.json",cfg)
    return actor,bank,cfg,out,tests,course,prior


def build(parent,i):
    net=new_region(parent,i)
    opt=torch.optim.AdamW(net.parameters(),lr=RATE,betas=BETAS,weight_decay=WD,foreach=False)
    return net,opt


def fit(out,cfg,arm,parent,tape):
    p=out/arm
    p.mkdir(exist_ok=True)
    if (p/"result.json").exists():
        return checked(out,arm,cfg)
    i=cfg["seed"]
    plan=schedule(i)
    tick=time.monotonic()
    key=sig([cfg,arm])
    net,opt=build(parent,i)
    assert raw_weights(net)==cfg["initial"]
    match=parity(parent,net,tape)
    path=p/"restart100.pt"
    trail=[]
    for j in range(1,111):
        row=learn(net,opt,tape,plan[j-1],j)
        if j==2:
            row["gradients"]={k:float(z.grad.norm()) for k,z in net.named_parameters()}
        trail.append(row)
        if j==100 and not path.exists():
            state=dict(net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),key=key,step=j)
            atomic(path,lambda f:torch.save(state,f))
    assert trail[0]["gradients"]["phrase.weight"]==0 and trail[0]["gradients"]["mix.weight"]>0
    assert trail[1]["gradients"]["phrase.weight"]>0
    other,second=build(parent,i)
    prev=torch.load(path,weights_only=True,map_location="cpu")
    assert (prev["key"],prev["step"])==(key,100)
    other.load_state_dict(prev["net"])
    assert raw_weights(other)==trail[99]["weights"]
    second.load_state_dict(prev["opt"])
    torch.set_rng_state(prev["rng"])
    for j in range(101,111):
        assert learn(other,second,tape,plan[j-1],j)==trail[j-1]
    assert raw_weights(net)==raw_weights(other)
    print(arm,i,"restart",match,round(time.monotonic()-tick,2),flush=True)
    for j in range(111,UPDATES+1):
        trail.append(learn(other,second,tape,plan[j-1],j))
        if j%384==0:
            print(arm,i,j,round(trail[-1]["objective"],4),round(time.monotonic()-tick,2),flush=True)
    save(p/"training.json",trail)
    file=p/"parameters.f32"
    if not file.exists():
        weights(file,other)
    assert raw_weights(other)==digest(file)==trail[-1]["weights"]
    save(p/"result.json",dict(setup=key,parity=match,training=digest(p/"training.json"),
         replayed=10,save=digest(path),ten=sig(trail[100:110]),trained=digest(file),
         steps=UPDATES,practice=digest(out/"course.json"),seconds=time.monotonic()-tick))
    return checked(out,arm,cfg)


def train(h,arm,i):
    actor,bank,cfg,out,_,course,_=prepare(h,arm,i)
    if not (out/"result.json").is_file():
        start=time.monotonic()
        data,receipt=tapes(actor,bank,course)
        assert receipt==read(control_address(h,arm,i)/"course.json")
        save(out/"course.json",receipt)
        print(arm,i,"prepared",cfg["count"],cfg["extra"],round(time.monotonic()-start,1),flush=True)
        for a in ARMS[::1 if i%2 else -1]:
            fit(out,cfg,a,actor.net.region,data[a])
            assert raw_weights(actor.net.region)==cfg["earlier"]
            assert proof(data[a].flat)==(receipt["paper"]["lights"] if a=="paper" else receipt["shuffled"])
    save(out/"result.json",{a:sig(checked(out,a,cfg)) for a in ARMS})


def restore(h,arm,i,lesson):
    actor,bank,cfg,out,tests,_,prior=prepare(h,arm,i)
    fit=checked(out,lesson,cfg)
    net=new_region(actor.net.region,i)
    assign(out/lesson/"parameters.f32",net)
    assert raw_weights(net)==fit["trained"]
    return out/lesson,link(actor,net),bank,cfg,fit,tests,prior


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    train(a.root,a.arm,a.seed)
