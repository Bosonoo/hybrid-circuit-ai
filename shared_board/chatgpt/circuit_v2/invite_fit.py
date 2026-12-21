"""INVITE. One new transient region on the constant calibrated writer."""
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hesitater_fit as cal
from hesitate_fit import (verify,main,setup,sig,digest,count,assign,read,weights,proof,
                          atomic,raw_weights,save)
from invite_cell import Invitation,Lights,SITES,LENGTH,attach
from invite_cases import VERSIONS,SEED,EXAMPLES,freeze
from invite_tape import build

TOTAL=768
BATCH=64
RATE=.003
DECAY=.002
BETAS=(.9,.98)
LOCK="c1f73246d95ae6147f51da1b60b5e36ec2566c1dde06e09d719946a397211b66"


def folder(root,a,i):
    return root/("v2invite"+a+str(i))


def new(i):
    setup("cpu",SEED+i)
    return Invitation()


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=RATE,betas=BETAS,weight_decay=DECAY,foreach=False)


def order(i):
    # Half of each batch is rehearsal. The remainder comprises sixteen
    # complete contrast pairs, sampled identically for both policies.
    g=torch.Generator().manual_seed(SEED+100+i)
    def sample(length):
        return torch.randint(length,(TOTAL,BATCH//2),generator=g)
    pair=sample(EXAMPLES*16)[:,:16]
    left=(pair//16)*41+2+2*(pair%16)
    names=torch.stack((left,left+1),-1).flatten(1)
    other=sample(EXAMPLES*9)
    earlier=other//9*41+other%9+32*(other%9>=2).long()
    return torch.cat((names,earlier),1)


def prepare(root,a,i):
    src,model,prev,atlas,_,_,c=cal.prepare(root,a,i)
    fixed=cal.actors(src,model,prev,c)["active"]
    train,exam,lock=freeze()
    assert lock==LOCK
    unit=new(i)
    out=folder(root,a,i)
    out.mkdir(exist_ok=True)
    cfg=dict(arm=a,seed=i,base=digest(src/"result.json"),origin=digest(src/"settings.json"),
      count=count(unit),initial=raw_weights(unit),seal=lock,sites=SITES,length=LENGTH,
      order=proof(order(i)),total=TOTAL,batch=BATCH,rate=RATE,decay=DECAY,betas=list(BETAS),
      rehearsal=32,gradient=1.,confidence=.65,mutable_added=0,engine=str(torch.__version__),
      code={k:digest(Path(__file__).with_name(k+".py")) for k in
        ("invite_cell","invite_tape","invite_fit","invite_cases","hesitate_fit",
         "hesitater_cell","hesitater_fit","notepad_desk","relevance_cell")})
    save(out/"settings.json",cfg)
    return out,fixed,atlas,train,exam,cfg


def objective(old,later,scope,live,labels):
    examples=labels.ge(0)
    assert examples[:32].all() and not examples[32:].any()
    target=labels[:32].bool()
    reach=later[:32,1]+later[:32,3]
    response=torch.where(target,reach,later[:32,2])
    pair=live[:32].reshape(-1,2)
    polarity=2*labels[:32:2].float()-1
    turn=F.softplus(-polarity*(pair[:,0]-pair[:,1])).mean()
    gate=F.binary_cross_entropy_with_logits(scope,examples.float())
    cue=F.binary_cross_entropy_with_logits(live[:32],target.float())
    acted=F.softplus(10*(.8-response)).mean()
    hold=(later[32:]-old[32:]).square().sum(-1).mean()
    return acted+gate+cue+.5*turn+8*hold,(gate,cue,acted,turn,hold)


def learn(model,optim,data,k,step):
    inputs,labels=data
    selected=Lights(*(x[k] for x in inputs))
    y=labels[k]
    optim.zero_grad(set_to_none=True)
    output,scope,live=model(selected)
    assert torch.equal(output[:,0],selected.menu[:,0])
    if step==1:
        assert torch.equal(output,selected.menu)
    loss,items=objective(selected.menu,output,scope,live,y)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    grad={z:float(v.grad.norm()) for z,v in model.named_parameters()} if step in (1,2,100,110,TOTAL) else {}
    optim.step()
    return dict(step=step,objective=float(loss.detach()),size=float(norm),weights=raw_weights(model),
        **dict(zip(("gate","cue","acted","turn","hold"),[float(x.detach()) for x in items])),
        ready=int((scope.gt(0)==y.ge(0)).sum()),correct=int((live[:32].gt(0)==y[:32].bool()).sum()),
        grad=grad)


# Restart protocol adapted from hesitate_fit.study. The new signals use a
# different schedule and different labels. All updated weights are checked.
def study(out,variant,cfg,data):
    p=out/variant
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return verify(p,variant,cfg)
    t=time.monotonic()
    key=sig([cfg,variant])
    i=cfg["seed"]
    model=new(i)
    assert raw_weights(model)==cfg["initial"]
    optim=optimizer(model)
    steps=order(i)
    inputs,labels=data
    labels=labels[VERSIONS.index(variant)]
    assert proof(steps)==read(out/"practice.json")["order"]
    data=inputs,labels
    trail=[]
    path=p/"restart100.pt"
    for j in range(1,111):
        trail.append(learn(model,optim,data,steps[j-1],j))
        if j==100 and not path.exists():
            obj=dict(net=model.state_dict(),optimizer=optim.state_dict(),step=j,recipe=key,
                    rng=torch.get_rng_state())
            atomic(path,lambda f:torch.save(obj,f))
    assert trail[0]['grad']['decision.weight']>0 and trail[0]['grad']['events.weight']>0
    assert trail[1]['grad']['join.weight']>0
    replica=new(i)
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



def train(root,a,i):
    out,actor,atlas,work,exam,cfg=prepare(root,a,i)
    session=None
    records={}
    for variant in VERSIONS:
        if not (out/variant/"result.json").is_file() and session is None:
            x,y,receipt=build(actor,atlas,work)
            save(out/"practice.json",dict(**receipt,order=cfg["order"]))
            session=x,y
        records[variant]=sig(study(out,variant,cfg,session))
    save(out/"result.json",records)


def actors(out,prior,cfg):
    res=dict(parent=prior)
    for v in VERSIONS:
        receipt=verify(out/v,v,cfg)
        assert read(out/"result.json")[v]==sig(receipt)
        m=new(cfg["seed"])
        assign(out/v/"parameters.f32",m)
        assert raw_weights(m)==receipt["trained"]
        res[v]=attach(prior,m)
    return res


if __name__=="__main__":
    main(train)
