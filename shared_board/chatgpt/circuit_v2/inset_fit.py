"""INSET. Matched new conductances, fixed parent verified against the update-4096 receipts."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import setup,atomic,store,proof,digest,count
from longview_load import prepared,checksum
from inset_cell import Inset,Pins,ascii_light,sheets,practice_loss,DIGITS,ROWS,TOTAL
from inset_cases import SALT,COUNT,STEPS,BATCH,ARMS,BODIES,lock,schedule,material,signature
from inset_body import Writing

HASH="cfcb9c9edbab4972f826c2c4fc9ddd47b1c2113ee94dc17da04eb7f91b6e0de3"


def read(p):
    return json.loads(p.read_bytes())


def folder(root,arm,i):
    return root/("v2inset"+arm+str(i))


def make(i):
    setup("cpu",SALT+i)
    return Inset()


def config(arm,i,parent):
    net=make(i)
    cases=lock()
    assert signature(cases)==HASH
    return dict(arm=arm,seed=i,view="fade",parent=parent["sha256"],fixture=cases,initial=checksum(net),
           device="cpu",salt=SALT,weights=count(net),total=parent["count"]+count(net),slots=ROWS,
           live=ROWS*TOTAL+DIGITS*16+3,torch=str(torch.__version__),cases=COUNT,batch=BATCH,
           steps=STEPS,lr=.003,beta1=.9,beta2=.98,l2=.002,clip=1.,spelling=4.,
           code={f:digest(Path(__file__).with_name(f+".py")) for f in
                 ("inset_cases","inset_cell","inset_body","inset_fit","wholeword_cell","ribbon_port",
                  "galley_cell","longview_load","book_train","refrain_run")})


def data(pin):
    train,_=material()
    optical=sheets([pin.encode(ascii_light("" if r["blank"] else r["page"])) for r in train])
    quests={q:pin.encode(ascii_light(q)).x for q in sorted(set(r["query"] for r in train))}
    questions=torch.stack([quests[r["query"]] for r in train])
    labels=torch.zeros(COUNT,DIGITS,dtype=torch.long)
    for j,r in enumerate(train):
        if r["target"]:
            text=pin.lexeme(ascii_light(r["target"]))+[3]
            assert len(text)<=DIGITS
            labels[j,:len(text)]=torch.tensor(text)
    release=torch.tensor([r["release"] for r in train])
    return optical.x,optical.pieces,questions,labels,release


def start(cfg):
    net=make(cfg["seed"])
    assert checksum(net)==cfg["initial"]
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["l2"],betas=(cfg["beta1"],cfg["beta2"]))
    return net,opt


def check_load(path,hash_value,cfg,version,step):
    assert digest(path)==hash_value
    saved=torch.load(path,map_location="cpu",weights_only=True)
    assert saved["tag"]==signature(cfg) and saved["arm"]==version and saved["step"]==step
    assert saved["next"]==step*cfg["batch"]
    return saved


def resume(net,opt,ck):
    net.load_state_dict(ck["weights"])
    opt.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["cpu"])


def restore(p,cfg,version):
    entry=read(p/(version+".json"))
    assert entry["replay"] and entry["settings"]==signature(cfg)
    ck=check_load(p/(version+"0768.pt"),entry["checkpoint"],cfg,version,STEPS)
    model=make(cfg["seed"])
    model.load_state_dict(ck["weights"])
    assert checksum(model)==entry["weights"]
    return model.eval().requires_grad_(False)


def fit(p,cfg,values,version):
    net,opt=start(cfg)
    tick=time.monotonic()
    lineup=torch.tensor(schedule(cfg["seed"])).view(STEPS,BATCH)
    X,S,Q,Y,R=values
    base=signature(cfg)
    def save(n):
        target=p/(version+("%04d.pt"%n))
        state=dict(weights=net.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
                   tag=base,arm=version,step=n,next=n*BATCH)
        if target.exists():
            prev=check_load(target,digest(target),cfg,version,n)
            a,b=start(cfg)
            resume(a,b,prev)
            assert proof(net,opt,(),[lineup[n-1]],[torch.tensor(n)])==proof(a,b,(),[lineup[n-1]],[torch.tensor(n)])
            torch.set_rng_state(state["cpu"])
        else:
            atomic(target,lambda t:torch.save(state,t))
        return digest(target)
    stats=[]
    losses=[]
    decisions=[]
    def update(t,log):
        j=lineup[t-1]
        index=j if version=="real" else j^1
        opt.zero_grad(set_to_none=True)
        z=net(X[index],S[index],Q[j])
        loss,parts=practice_loss(net,z,Y[j],R[j])
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if log and (t in (1,2,10,100,110) or not t%64):
            grads={k.replace(".","_"):float(v.grad.norm()) for k,v in net.named_parameters()}
            if t in (1,2):
                assert min(grads.values())>0
            stats.append(dict(step=t,loss=float(loss.detach()),spelling=float(parts[0]),active=float(parts[1]),
                    release=float(parts[2]),norm=float(g),weights=checksum(net),**grads))
        if 100<t<=110:
            decisions.append(z.evidence.detach().argmax(1))
            losses.append(loss.detach())
    for t in range(1,101):
        update(t,True)
    ck=save(100)
    for t in range(101,111):
        update(t,True)
    expected=proof(net,opt,(),decisions,losses)
    del net,opt
    net,opt=start(cfg)
    resume(net,opt,check_load(p/(version+"0100.pt"),ck,cfg,version,100))
    losses.clear()
    decisions.clear()
    for t in range(101,111):
        update(t,False)
    assert proof(net,opt,(),decisions,losses)==expected
    for t in range(111,STEPS+1):
        update(t,True)
    final=save(STEPS)
    entry=dict(settings=base,arm=version,stats=stats,checkpoint=final,early=ck,proof=expected,
               replay=True,weights=checksum(net),seconds=time.monotonic()-tick)
    store(p/(version+".json"),entry)
    print(cfg["arm"],cfg["seed"],version,round(stats[0]["loss"],5),round(stats[-1]["loss"],5),
          round(entry["seconds"],3),"verified",flush=True)


@torch.no_grad()
def parity(reader,port,pin,field):
    actor=Writing(reader,port,pin,field)
    raw=torch.tensor([[0,1,*reader.tokens("I saw a house."),3,2]]*3)
    sample=["What is the first word there?"]*3
    _,s=reader.net(raw)
    first=actor.start(s)
    y,legacy=reader.advance([[1,*reader.tokens(q),3,2] for q in sample],s)
    x,active=actor.query(first,sample)
    assert torch.equal(x,y)
    for n in range(4):
        choice=y.masked_fill(~port.mask,-torch.inf).argmax(-1)
        y,legacy=reader.net(choice[:,None],legacy)
        x,active=actor.net(choice[:,None],active)
        assert torch.equal(x,y)
        x,y=x[:,0],y[:,0]
    assert all(torch.equal(x,y) for e,v in zip(active[:-1],legacy,strict=True) for x,y in zip(e,v,strict=True))
    return 15


def run(root,arm,i):
    p=folder(root,arm,i)
    reader,port,parent=prepared(root,arm,i,"fade")
    cfg=config(arm,i,parent)
    pins=Pins(reader.net.embedding.weight,port)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    checks=parity(reader,port,pins,make(i))
    values=data(pins)
    stakes=dict()
    for version in ARMS if i%2 else ARMS[::-1]:
        name=p/(version+".json")
        if not name.exists():
            fit(p,cfg,values,version)
        tried=restore(p,cfg,version)
        checks+=parity(reader,port,pins,tried)
        stakes[version]=digest(name)
    result=dict(locked=signature(cfg),records=stakes,parity=checks)
    if not (p/"result.json").exists():
        store(p/"result.json",result)
    assert result==read(p/"result.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
