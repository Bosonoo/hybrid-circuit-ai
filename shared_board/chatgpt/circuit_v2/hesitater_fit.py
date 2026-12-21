"""Calibrate four coefficients on a new practice stream. HESITATE never changes."""
import sys
from pathlib import Path
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hesitate_fit as base
from hesitater_cases import SEED,VARIANTS,prepare as cases,sig
from hesitater_cell import Level,Scale,loss_for
from hesitater_tape import build
from notepad_train import save,atomic,read,digest,proof,setup
from hesitate_cell import attach

LOCK="0dd5761fd04b2272c27b0da21b798fafc17d4e99a0f897562197a341a3090790"
RATE=.03
TOTAL=384


def folder(root,arm,i):
    return root/("v2hesitater"+arm+str(i))


def prepare(root,arm,i):
    setup("cpu",SEED+i)
    parent,actor,atlas,_,_,cfg,*_=base.prepare(root,arm,i)
    active=base.actors(parent,actor,cfg)["active"]
    train,panels,k=cases()
    assert k==LOCK
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    stamp=dict(arm=arm,seed=i,base=digest(parent/"result.json"),settings=digest(parent/"settings.json"),
       source=digest(parent/"active"/"parameters.f32"),version=str(torch.__version__),
       seal=k,programs={x:digest(Path(__file__).with_name(x+".py")) for x in
              ("hesitater_cell","hesitater_fit","hesitater_cases","hesitater_tape",
               "hesitate_fit","hesitate_cell","notepad_cell","relevance_cell")},
       rate=RATE,total=TOTAL,clip=1.,new_parameters=4)
    save(out/"settings.json",stamp)
    return out,actor,active,atlas,train,panels,stamp


def signals(actor,active,atlas,items,i):
    (inp,labels,pairs,swap),info=build(actor,atlas,items,i)
    with torch.no_grad():
        prior,scope,ready=active.net.compass(inp)
        assert torch.equal(prior,Level()(inp.menu,scope,ready)[0])
        assert torch.equal(labels[:,0],labels[swap,0])
        assert torch.equal(ready[labels[:,1]<0],ready[swap][labels[:,1]<0])
        assert (ready!=ready[swap]).any()
        sample=(inp.menu,scope,ready,labels[:,1],pairs)
        packet=dict(active=sample,mixed=(inp.menu,scope,ready[swap],labels[:,1],pairs))
    return packet,dict(info,decision=proof(prior),context=proof(scope),reliability=proof(ready))


def validate(path,cfg,v):
    r=read(path/"result.json")
    assert r["signature"]==sig([cfg,v,digest(path.parent/"practice.json")])
    assert r["final"]==digest(path/"training.json")
    assert r["checkpoint"]==digest(path/"step100.pt")
    assert r["count"]==TOTAL and r["repeat"]==10
    assert len(r["adjust"])==4
    return r


def fresh():
    model=Level()
    return model,torch.optim.Adam(model.parameters(),lr=RATE,foreach=False)


def tick(model,optimizer,packet,j):
    optimizer.zero_grad(set_to_none=True)
    loss,(risk,scope,guard),count=loss_for(model,*packet)
    assert torch.isfinite(loss)
    loss.backward()
    strength=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(step=j,objective=float(loss.detach()),risk=float(risk.detach()),
         scope=float(scope.detach()),guard=float(guard.detach()),right=int(count),
         size=float(strength),**{"level"+str(k):x for k,x in enumerate(model.adjust.detach().tolist())})


def fit(out,cfg,v,packet):
    path=out/v
    path.mkdir(exist_ok=True)
    if (path/"result.json").exists():
        return validate(path,cfg,v)
    t=time.monotonic()
    pointer=path/"step100.pt"
    key=sig([cfg,v,digest(out/"practice.json")])
    model,optimizer=fresh()
    rows=[]
    for j in range(1,111):
        rows.append(tick(model,optimizer,packet,j))
        if j==100 and not pointer.exists():
            checkpoint=dict(step=j,weights=model.state_dict(),optim=optimizer.state_dict(),
                    rng=torch.get_rng_state(),signature=key)
            atomic(pointer,lambda f:torch.save(checkpoint,f))
    assert rows[0]["size"]>0
    m,o=fresh()
    restart=torch.load(pointer,map_location="cpu",weights_only=True)
    assert restart["signature"]==key and restart["step"]==100
    m.load_state_dict(restart["weights"])
    o.load_state_dict(restart["optim"])
    torch.set_rng_state(restart["rng"])
    assert [tick(m,o,packet,j) for j in range(101,111)]==rows[100:]
    for j in range(111,TOTAL+1):
        rows.append(tick(m,o,packet,j))
    save(path/"training.json",rows)
    final=m.adjust.detach().tolist()
    save(path/"result.json",dict(count=TOTAL,repeat=10,ten=sig(rows[100:110]),
         signature=key,checkpoint=digest(pointer),final=digest(path/"training.json"),
         adjust=final,seconds=time.monotonic()-t))
    print(v,rows[0]["right"],rows[-1]["right"],[round(x,4) for x in final],flush=True)
    return validate(path,cfg,v)


def train(root,arm,i):
    out,actor,active,atlas,train0,_,cfg=prepare(root,arm,i)
    if not (out/"result.json").exists():
        packet,info=signals(actor,active,atlas,train0,i)
        save(out/"practice.json",info)
        for v in VARIANTS[::1 if i%2 else -1]:
            fit(out,cfg,v,packet[v])
    save(out/"result.json",{v:sig(validate(out/v,cfg,v)) for v in VARIANTS})


def actors(out,actor,active,cfg):
    group=dict(prior=active)
    for v in VARIANTS:
        saved=validate(out/v,cfg,v)
        assert read(out/"result.json")[v]==sig(saved)
        layer=Level()
        with torch.no_grad():
            layer.adjust.copy_(torch.tensor(saved["adjust"]))
        group[v]=attach(actor,Scale(active.net.compass,layer))
    return group


if __name__=="__main__":
    base.main(train)
