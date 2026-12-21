"""CODA. Refit only the single language region shared by paper and the owner pane."""
import argparse
import copy
from pathlib import Path
import sys
import time
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_cases import ARMS,SEED,material,sig
from notepad_cell import DeskRegion,CurrentDesk,FIELD,STEPS,CHANNELS,VALUE,STATE_SIZE
from notepad_course import lessons,Tape
from notepad_train import (learn,save,setup,schedule,proof,raw_weights,count,weights,digest,read,
                           assign,atomic,UPDATES,PASSES,BATCH,LESSONS,BETAS,WD,CODES)
from lookback_run import setup as previous,Retina,THRESHOLD,MODELS

SEAL="1817460e99d965f750ce5e504caaa4f53e1e4baad0af4d3d46e7e92704080c46"
RATE=.002


class CodaRegion(DeskRegion):
    def __init__(self):
        super().__init__()
        self.phrase=nn.Linear(FIELD,VALUE)
        self.mix=nn.Linear(FIELD,STEPS)
        nn.init.zeros_(self.mix.bias)
        nn.init.zeros_(self.mix.weight)

    def update(self,z,hold,delta,obs,s):
        action,m=super().update(z,hold,delta,obs,s)
        v=self.phrase(m.recent).reshape_as(m.read).tanh()
        mix=self.mix(m.recent).tanh().unsqueeze(-1)
        return action,m._replace(read=m.read+mix*(v-m.read))


def new_region(parent,i):
    setup("cpu",SEED+i)
    net=CodaRegion()
    lost,unknown=net.load_state_dict(parent.state_dict(),strict=False)
    assert set(lost)=={"phrase.weight","phrase.bias","mix.weight","mix.bias"} and not unknown
    return net


def link(actor,region):
    shell=copy.copy(actor.desk)
    shell.net=CurrentDesk(actor.net.body,region,actor.net.port).eval().requires_grad_(False)
    return Retina(shell,True)


def location(h,arm,i):
    return h/("v2coda"+arm+str(i))


def config(parent,arm,i,old):
    net=new_region(parent,i)
    return dict(seal=SEAL,seed=i,arm=arm,previous=sig(old),rate=RATE,beta1=BETAS[0],
             beta2=BETAS[1],decay=WD,clip=1.,batch=BATCH,updates=UPDATES,passes=PASSES,
             gate=THRESHOLD,steps=STEPS,channels=CHANNELS,strength=CODES,lessons=LESSONS,
             initial=raw_weights(net),earlier=raw_weights(parent),order=proof(schedule(i)),
             count=count(net),extra=count(net)-sum(p.numel() for p in parent.parameters()),
             state=STATE_SIZE,added_state=0,engine=str(torch.__version__),
             code={k:digest(Path(__file__).with_name(k+".py")) for k in
                ("coda_fit","coda_cases","lookback_run","notepad_cases","notepad_course",
                 "notepad_cell","notepad_train","wholeword_cell","book_train")})


def prepare(h,arm,i):
    _,actor,bank,old,_=previous(h,arm,i)
    tests,course,prior,stamp=material(h)
    assert sig(stamp)==SEAL
    cfg=config(actor.net.region,arm,i,old)
    out=location(h,arm,i)
    out.mkdir(exist_ok=True)
    save(out/"settings.json",cfg)
    return actor,bank,cfg,out,tests,course,prior


def tapes(actor,bank,course):
    # Render and feed all practice characters once. Recompute changed
    # views in the control, splicing only the final file's actual currents.
    first,second=map(course.get,ARMS)
    ids=[i for i,q in enumerate(first) if q!=second[i]]
    assert len(ids)==288 and all((j^1) in ids for j in ids)
    a,measure=lessons(actor,bank,first)
    b,extra=lessons(actor,bank,[second[j] for j in ids],ids)
    flat=a.flat.clone()
    drift=0.
    for i,j in enumerate(ids):
        assert first[j][:-1]==second[j][:-1] and first[j][-1][1:]==second[j][-1][1:]
        assert first[j][-1][-1] and first[j][-1][0]==second[j^1][-1][0]
        for x in ("kind","sites","answer","tag"):
            assert torch.equal(getattr(a,x)[j],getattr(b,x)[i])
        t=len(first[j])-1
        u,v=int(a.starts[j,t]),int(b.starts[i,t])
        width=int(a.sites[j,t])
        earlier=int(a.sites[j,:t].sum())
        drift=max(drift,float((flat[u-earlier:u]-b.flat[v-earlier:v]).abs().max()))
        flat[u:u+width]=b.flat[v:v+width]
    assert drift<.002 and not torch.equal(flat,a.flat)
    changed=Tape(flat,a.n,a.sites,a.kind,a.tag,a.answer)
    return dict(paper=a,shuffled=changed),dict(paper=measure,shuffled=proof(flat),recomputed=extra,
                 max_prefix=drift,retained_exact_prefix=1,changed=len(ids))


def parity(parent,region,data):
    with torch.no_grad():
        ids=torch.arange(0,LESSONS,13)
        pulse,tag,visible,_,_=data.take(ids)
        old=parent(pulse,tag,visible)
        new=region(pulse,tag,visible)
        assert all(torch.equal(x,y) for x,y in zip(old,new,strict=True))
        return dict(visits=len(ids),observations=int(visible.sum()),exact=1)


def checked(out,arm,cfg):
    p=out/arm
    rec=read(p/"result.json")
    assert rec["setup"]==sig([cfg,arm])
    assert rec["trained"]==digest(p/"parameters.f32") and rec["steps"]==UPDATES
    assert rec["save"]==digest(p/"restart100.pt")
    assert rec["training"]==digest(p/"training.json") and rec["replayed"]==10
    assert rec["practice"]==digest(out/"course.json")
    return rec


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
