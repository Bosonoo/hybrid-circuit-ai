"""ABSENCE. Adjust only the weight and value of the existing empty read."""
from pathlib import Path
import argparse
import copy
import time
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from absence_cases import (COUNT,UPDATE,ISSUES,SOURCES,SIZE,STYLES,material,sig)
from notepad_course import lessons
from notepad_train import (SEAL,MODELS,use,proof_case,directory,save,digest,read,atomic,store,
                         weights,assign,raw_weights,required,proof,STEPS,CODES,CHANNELS,setup)
from notepad_cell import FIELD
from wholeword_cell import VALUE

STAMP="bde911b5fda2838d25da56ebdc8da70fa27ebfefbc2cda5dc2c3738de6b1c684"
SIZE0=24
PASSES=64
END=PASSES*COUNT//SIZE0
RATE=.015
BETAS=(.9,.98)
WD=.002
EPS=.00002
ADAPTED=FIELD+1+VALUE


def path(root,arm,seed):
    return root/("v2absence"+arm+str(seed))


def cases():
    deck,practice,bounds=material()
    assert sig(bounds)==STAMP and bounds["earlier"]==SEAL
    return deck,practice,bounds


def order(i):
    g=np.random.default_rng(UPDATE+i)
    a=np.stack([g.permutation(COUNT) for _ in range(PASSES)]).astype("<i8")
    assert np.array_equal(np.sort(a,1),np.tile(np.arange(COUNT),(PASSES,1)))
    return torch.from_numpy(a.reshape(END,SIZE0))


def config(arm,i,old,fit):
    return dict(arm=arm,seed=i,course=STAMP,old=sig(old),fit=sig(fit),initial=fit["parameters"],
            selected=ADAPTED,practice=COUNT,start=UPDATE+i,updates=END,batch=SIZE0,epochs=PASSES,
            rate=RATE,decay=WD,routing=1.,clip=1.,signal=CODES,drift=EPS,
            beta1=BETAS[0],beta2=BETAS[1],order=proof(order(i)),source=sig(required()),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in ("absence_cases","absence_fit")})


class Posts(NamedTuple):
    recent:torch.Tensor
    summary:torch.Tensor
    stored:torch.Tensor
    target:torch.Tensor
    active:torch.Tensor
    page:torch.Tensor
    empty:torch.Tensor


def slice_posts(data,ids):
    return Posts(*(x[ids] for x in data))


def response(net,views):
    contrast=net.none(views.recent).squeeze(-1)-views.summary
    q=contrast.sigmoid().unsqueeze(-1)
    return (1.-q)*views.stored+q*net.null.tanh(),contrast


@torch.no_grad()
def frozen(net,practice):
    # Rearrange the existing 33-way competition into 32-way competition
    # followed by its weight against contact 33. The parent is unchanged.
    keep=[]
    drift=0.
    n=len(practice.kind)
    steps=practice.kind.shape[1]
    for start in range(0,n,SIZE0):
        ids=torch.arange(start,min(n,start+SIZE0))
        inputs,tags,on,kind,wants=practice.take(ids)
        prediction=net(inputs,tags,on).spelling
        values=net.layers(inputs,tags.reshape(-1,2))
        z,h,d=(t.reshape(len(ids),on.shape[1],*t.shape[1:]) for t in values)
        state=net.rest(len(ids))
        logs=[]
        for j in range(on.shape[1]):
            _,state=net.update(z[:,j],h[:,j],d[:,j],tags[:,j],state)
            v=net.ask(state.recent)
            storage=torch.bmm(v.softmax(-1).unsqueeze(1),state.bank).squeeze(1)
            logs.append((state.recent,v.logsumexp(-1),storage))
        data=Posts(*(torch.stack(t,1) for t in zip(*logs,strict=True)),wants,
                   (wants!=0).any(-1),tags[:,:,0].bool(),tags[:,:,1].bool())
        assert data.active.any() and not (data.empty&~data.page).any()
        check=response(net,data)[0].reshape_as(prediction)
        drift=max(drift,float((check-prediction).abs()[on].max()))
        assert drift<=EPS
        def padded(x):
            place=x.new_zeros((len(x),steps,*x.shape[2:]))
            place[:,:x.shape[1]]=x
            return place
        keep.append(Posts(*map(padded,data)))
    return Posts(*(torch.cat(t) for t in zip(*keep,strict=True))),drift


@torch.no_grad()
def verify(net,tape,posts):
    delta=0.
    for j in range(0,len(tape.kind),SIZE0):
        ids=torch.arange(j,min(j+SIZE0,len(tape.kind)))
        x,tag,on,_,_=tape.take(ids)
        old=net(x,tag,on).spelling.flatten(2)
        updated=response(net,slice_posts(posts,ids))[0][:,:on.shape[1]]
        delta=max(delta,float((old-updated).abs()[on].max()))
    assert delta<=EPS
    return delta


def fitting(net,data,issue):
    values,choice=response(net,data)
    expected=data.target
    active=expected>0
    predicted=values.reshape(*expected.shape,CHANNELS)
    bit=net.alphabet[expected]*predicted
    base=(F.softplus(-CODES*bit).mean(-1)*active).sum()/active.sum()
    # Positive label comes only from the paired blank-page lessons.
    # Both arms compute it. Only the labelled arm differentiates it.
    identify=F.binary_cross_entropy_with_logits(choice[data.active],data.empty[data.active].float())
    loss=base+int(issue=="label")*identify
    diagnostics=dict(write=float(base.detach()),route=float(identify.detach()))
    with torch.no_grad():
        valid=((bit>0).all(-1)|~active).all(-1)
        for k,sel in [("empty",data.empty),("ink",data.page&~data.empty),("memory",~data.page)]:
            used=data.active&sel
            diagnostics[k]=int(used.sum())
            diagnostics[k+"_correct"]=int((valid&used).sum())
            diagnostics[k+"_null"]=int(((choice>=0)&used).sum())
            diagnostics[k+"_mass"]=float(choice[used].sigmoid().double().sum())
    return loss,diagnostics


def learn(net,opt,data,issue,ids,t):
    opt.zero_grad(set_to_none=True)
    loss,entry=fitting(net,slice_posts(data,ids),issue)
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert all(torch.isfinite(p.grad).all() if p.requires_grad else p.grad is None for p in net.parameters())
    entry.update(step=t,loss=float(loss.detach()),norm=float(g),
                 null_gradient=float(net.null.grad.norm()),contact_gradient=float(net.none.weight.grad.norm()))
    opt.step()
    return entry


def init(initial,i):
    setup("cpu",UPDATE+i)
    model=copy.deepcopy(initial).requires_grad_(False)
    selected=[model.null,*model.none.parameters()]
    assert sum(t.numel() for t in selected)==ADAPTED==289
    for p in selected:
        p.requires_grad_(True)
    return model,torch.optim.AdamW(selected,lr=RATE,betas=BETAS,weight_decay=WD,foreach=False)


def identical(old,new):
    assert old.state_dict().keys()==new.state_dict().keys()
    for k,v in old.state_dict().items():
        if k not in ("none.weight","none.bias","null"):
            assert torch.equal(v,new.state_dict()[k]),k
def receipt(where,cfg,issue):
    place=where/issue
    saved=read(place/"result.json")
    assert saved["lesson"]==sig([cfg,issue])
    assert saved["parameters"]==digest(place/"parameters.f32")
    assert saved["curve"]==digest(place/"training.json")
    assert saved["snapshot"]==digest(place/"restart.pt")
    assert saved["replay"]==110 and saved["through"]==END
    assert saved["drift"]<=EPS
    return saved


def fit(where,cfg,base,tape,posts,i,issue):
    folder=where/issue
    folder.mkdir(exist_ok=True)
    if (folder/"result.json").is_file():
        return receipt(where,cfg,issue)
    source=sig([cfg,issue])
    check=folder/"restart.pt"
    t=time.monotonic()
    course=order(i)
    net,opt=init(base,i)
    assert cfg["initial"]==raw_weights(net)
    trail=[]
    for j in range(1,111):
        trail.append(learn(net,opt,posts,issue,course[j-1],j))
        if j==100 and not check.exists():
            bundle=dict(data=source,through=j,net=net.state_dict(),optim=opt.state_dict(),
                           random=torch.get_rng_state())
            atomic(check,lambda f:torch.save(bundle,f))
    other,opt2=init(base,i)
    hold=torch.load(check,map_location="cpu",weights_only=True)
    assert hold["data"]==source and hold["through"]==100
    other.load_state_dict(hold["net"])
    opt2.load_state_dict(hold["optim"])
    torch.set_rng_state(hold["random"])
    for j in range(101,111):
        assert trail[j-1]==learn(other,opt2,posts,issue,course[j-1],j)
    assert raw_weights(net)==raw_weights(other)
    for j in range(111,END+1):
        trail.append(learn(other,opt2,posts,issue,course[j-1],j))
    identical(base,other)
    save(folder/"training.json",trail)
    out=folder/"parameters.f32"
    if not out.exists():
        weights(out,other)
    assert digest(out)==raw_weights(other)
    with torch.no_grad():
        _,result=fitting(other,posts,issue)
    drift=verify(other,tape,posts)
    print(issue,i,round(time.monotonic()-t,2),result,flush=True)
    store(folder/"result.json",dict(lesson=source,parameters=digest(out),curve=digest(folder/"training.json"),
           snapshot=digest(check),ten=sig(trail[100:110]),replay=110,through=END,
           seconds=time.monotonic()-t,drift=drift,result=result))
    return receipt(where,cfg,issue)


def check(root,arm,i,key):
    folder=path(root,arm,i)
    actor,bank,old,fit=use(root,arm,i,"own")
    p=read(folder/"settings.json")
    assert p==config(arm,i,old,fit)
    if key=="own":
        return actor,bank,p,fit
    saved=receipt(folder,p,key)
    net=actor.net.region
    before=copy.deepcopy(net)
    assign(folder/key/"parameters.f32",net)
    assert raw_weights(net)==saved["parameters"]
    identical(before,net)
    return actor,bank,p,saved


def run(root,arm,i):
    _,practice,deck=cases()
    actor,bank,old,initial=use(root,arm,i,"own")
    folder=path(root,arm,i)
    folder.mkdir(exist_ok=True)
    cfg=config(arm,i,old,initial)
    save(folder/"settings.json",cfg)
    if (folder/"result.json").is_file():
        for key in ISSUES:
            receipt(folder,cfg,key)
        return
    t=time.monotonic()
    base=actor.net.region
    tape,values=lessons(actor,bank,practice)
    posts,drift=frozen(base,tape)
    hashes={k:proof(v) for k,v in posts._asdict().items()}
    assert int(posts.empty.sum())==96 and int(posts.page.sum())==384
    with torch.no_grad():
        _,grade=fitting(base,posts,"plain")
    diagnostic=dict(source=sig(cfg),seal=deck,inputs=values,cache=hashes,drift=drift,result=grade)
    if not (folder/"before.json").exists():
        store(folder/"before.json",dict(diagnostic,seconds=time.monotonic()-t))
    assert read(folder/"before.json")==dict(diagnostic,seconds=read(folder/"before.json")["seconds"])
    print(arm,i,"baseline",round(time.monotonic()-t,2),grade,flush=True)
    modes={}
    for issue in ISSUES[::1 if i%2 else -1]:
        modes[issue]=sig(fit(folder,cfg,base,tape,posts,i,issue))
        assert {k:proof(v) for k,v in posts._asdict().items()}==hashes
        assert raw_weights(base)==cfg["initial"]
    save(folder/"result.json",dict(arms=modes,prior=digest(folder/"before.json"),source=sig(cfg)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=MODELS)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    cli=parser.parse_args()
    run(cli.root,cli.arm,cli.seed)
