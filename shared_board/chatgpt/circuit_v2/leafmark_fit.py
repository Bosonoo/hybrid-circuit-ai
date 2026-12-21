"""LEAFMARK. Fit the new field alone, holding the full writer unchanged."""
from pathlib import Path
import argparse
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reopen_run as r
from leafmark_cases import freeze,sig,ARMS,LESSONS,SEED
from leafmark_cell import Leaf,Light,packet,encode,Chamber
from notepad_train import save,raw_weights,count,setup,assign,weights,atomic,proof,digest,read

LOCK="91cf216faabda2dd7104163d486da5099dddaca26349a31ed3a2256420b98288"
LR=.003
BETAS=(.9,.98)
BATCH=24
PASSES=16
DECAY=.002
TOTAL=LESSONS*PASSES//BATCH


def folder(h,f,i,c):
    return h/("v2leafmark"+c+f+str(i))


def new(i,v):
    assert v in ARMS
    setup("cpu",SEED+i)
    return Leaf()


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=LR,betas=BETAS,weight_decay=DECAY,foreach=False)


def order(i):
    g=torch.Generator().manual_seed(SEED+101+i)
    return torch.stack([torch.randperm(LESSONS,generator=g) for _ in range(PASSES)]).reshape(TOTAL,BATCH)


def prepare(root,f,i,c):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,test,seal=freeze()
    assert seal==LOCK
    origin=r.prepare(root,f,i,c)
    cases,prior,old,meta,pair,w,bank=origin
    receipt=r.load(prior/"result.json")
    assert receipt["config"]==r.signature(meta)
    for k,v in receipt["cases"].items():
        assert v==digest(prior/("case"+k+".json"))
    assert not any(p.requires_grad for p in pair[0].net.parameters())
    sensor=Light(pair[0].net,pair[1])
    out=folder(root,f,i,c)
    out.mkdir(exist_ok=True)
    a=new(i,ARMS[0])
    assert raw_weights(a)==raw_weights(new(i,ARMS[1]))
    cfg=dict(seed=i,course=c,family=f,reopen=digest(prior/"result.json"),
        parent=digest(prior/"settings.json"),seal=seal,initial=raw_weights(a),
        lessons=LESSONS,order=proof(order(i)),rate=LR,betas=list(BETAS),decay=DECAY,
        steps=TOTAL,clip=1.,passes=PASSES,batch=BATCH,engine=str(torch.__version__),
        count=count(a),lexical=proof(sensor.words),source={s:digest(Path(__file__).with_name(s+".py"))
            for s in ("leafmark_cell","leafmark_fit","leafmark_cases","wholeword_cell",
                      "notepad_cases","notepad_train","reopen_finish","reopen_run","tailpiece_run")})
    save(out/"settings.json",cfg)
    return out,origin,test,data,sensor,cfg


def lessons(sensor,examples):
    groups=[]
    target=[]
    for p,v,q,word,a,b in examples:
        groups.append([sensor.line(encode(x),k==1) for k,x in enumerate((p,v,q))])
        z=sensor.letters(encode(word)) if word else torch.zeros(12,dtype=torch.long)
        assert bool(a)==bool(word) and (not word or bool(z.eq(3).any()))
        target.append([a,b,*z.tolist()])
    goal=torch.tensor(target)
    return (groups,goal),dict(target=proof(goal),current=proof(torch.cat([x for g in groups for x in g])),
        counts=proof(torch.tensor([[len(x) for x in g] for g in groups])),active=int(goal[:,0].sum()),
        final=int(goal[:,1].sum()),complete=int(goal[:,2:].eq(3).sum()))


def verify(p,v,cfg):
    r=read(p/"result.json")
    assert r["configuration"]==sig([cfg,v]) and r["trained"]==digest(p/"parameters.f32")
    assert r["repeated"]==10 and r["steps"]==TOTAL and r["training"]==digest(p/"training.json")
    assert digest(p/"restart100.pt")==r["checkpoint"]
    assert r["lesson"]==digest(p.parent/"practice.json")
    return r


def learn(model,optim,data,k,step):
    order0,goal=data
    x=packet([order0[n] for n in k.tolist()])
    ids=goal[k,2:]
    use,stop=goal[k,:2].float().unbind(-1)
    active=use.bool()
    optim.zero_grad(set_to_none=True)
    res,end=model.update(model.initial(len(k)),x)
    if step==1:
        trial=Chamber(res.bank,res.active,res.gate,end,True)
        current=model.return_current(trial)
        assert not current[1].any()
        old=torch.linspace(-1.,1.,4096)
        assert all(torch.equal(model.combine(old,current,j),old) for j in range(13))
    good=ids.ne(0)
    margin=model.alphabet[ids]*res.active
    loss=F.softplus(-6.*margin[good]).mean()+F.binary_cross_entropy_with_logits(res.gate,use)
    loss=loss+F.binary_cross_entropy_with_logits(end[active],stop[active])
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    grad={k0:float(p.grad.norm()) for k0,p in model.named_parameters()} if step in (1,2,100,110,TOTAL) else {}
    optim.step()
    precise=((margin.detach()>0).all(-1)|~good).all(-1)
    return dict(step=step,size=float(norm),objective=float(loss.detach()),weights=raw_weights(model),
        active=int(active.sum()),all_bits=int((precise&active).sum()),
        gate=int((res.gate.gt(0)==active).sum()),stop=int(((end.gt(0)==stop.bool())&active).sum()),grad=grad)


def study(out,variant,cfg,data):
    p=out/variant
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return verify(p,variant,cfg)
    t=time.monotonic()
    key=sig([cfg,variant])
    i=cfg["seed"]
    model=new(i,variant)
    assert raw_weights(model)==cfg["initial"]
    optim=optimizer(model)
    steps=order(i)
    trail=[]
    path=p/"restart100.pt"
    for j in range(1,111):
        trail.append(learn(model,optim,data,steps[j-1],j))
        if j==100 and not path.exists():
            obj=dict(net=model.state_dict(),optimizer=optim.state_dict(),step=j,recipe=key,
                    rng=torch.get_rng_state())
            atomic(path,lambda f:torch.save(obj,f))
    assert all(trail[0]['grad'][k+'.weight']>0 for k in ('lift','write','speak','ask','stop'))
    replica=new(i,variant)
    other=optimizer(replica)
    pack0=torch.load(path,map_location="cpu",weights_only=True)
    assert (pack0["recipe"],pack0["step"])==(key,100)
    replica.load_state_dict(pack0["net"])
    other.load_state_dict(pack0["optimizer"])
    torch.set_rng_state(pack0["rng"])
    assert raw_weights(replica)==trail[99]["weights"]
    for j in range(101,111):
        assert learn(replica,other,data,steps[j-1],j)==trail[j-1]
    assert raw_weights(replica)==raw_weights(model)
    for j in range(111,TOTAL+1):
        trail.append(learn(replica,other,data,steps[j-1],j))
        if j%256==0:
            print(variant,i,j,round(trail[-1]["objective"],4),round(time.monotonic()-t,1),flush=True)
    save(p/"training.json",trail)
    dest=p/"parameters.f32"
    if not dest.is_file():
        weights(dest,replica)
    assert digest(dest)==raw_weights(replica)==trail[-1]["weights"]
    save(p/"result.json",dict(configuration=key,trained=digest(dest),training=digest(p/"training.json"),
            lesson=digest(out/"practice.json"),checkpoint=digest(path),ten=sig(trail[100:110]),
            repeated=10,steps=TOTAL,seconds=time.monotonic()-t))
    return verify(p,variant,cfg)


def train(root,f,i,c):
    out,origin,test,data,sensor,cfg=prepare(root,f,i,c)
    if not (out/"result.json").exists():
        t=time.monotonic()
        practice={}
        recap={}
        for v in ARMS:
            practice[v],recap[v]=lessons(sensor,data[v])
        assert torch.equal(practice["true"][1],practice["exchange"][1])
        assert all(torch.equal(a[1],b[1]) for j,a in enumerate(practice["true"][0])
                   for b in (practice["exchange"][0][j^1],))
        save(out/"practice.json",recap)
        print(f,i,c,cfg["count"],recap["true"]["active"],round(time.monotonic()-t,1),flush=True)
        for v in ARMS[::1 if i%2 else -1]:
            study(out,v,cfg,practice[v])
            assert proof(sensor.words)==cfg["lexical"]
    save(out/"result.json",{v:sig(verify(out/v,v,cfg)) for v in ARMS})


def trained(out,cfg):
    models={}
    for v in ARMS:
        record=verify(out/v,v,cfg)
        assert read(out/"result.json")[v]==sig(record)
        m=new(cfg["seed"],v)
        assign(out/v/"parameters.f32",m)
        assert raw_weights(m)==record["trained"]
        models[v]=m.eval().requires_grad_(False)
    return models


def main(action):
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=r.FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=r.COURSES)
    a=cli.parse_args()
    action(a.root,a.family,a.seed,a.course)


if __name__=="__main__":
    main(train)
