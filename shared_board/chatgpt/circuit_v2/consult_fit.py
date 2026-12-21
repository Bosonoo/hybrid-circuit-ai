"""CONSULT. Fit one equal-sized return path. The underlying circuit stays frozen."""
from pathlib import Path
import argparse
import copy
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consult_cell import Consult,ReturnPath,SIZE,WIDTH,GAP
from consult_practice import examples,cases,SEAL,sig
from consult_cases import RNG,METHODS,COUNT
from lookback_run import setup as previous,THRESHOLD,read,MODELS,digest,save,Retina
from notepad_train import raw_weights,setup,atomic,proof,weights,assign,count

BATCH=64
TOTAL=1024
RATE=.005
BETAS=(.9,.98)
DECAY=.002


def folder(root,arm,i):
    return root/("v2consult"+arm+str(i))


def order(i,n):
    g=torch.Generator().manual_seed(RNG+200+i)
    return torch.randint(n,(TOTAL,BATCH),generator=g)


def model(seed):
    setup("cpu",RNG+seed)
    return ReturnPath()


def config(old,seed,arm):
    first=model(seed)
    n=COUNT*15
    return dict(arm=arm,seed=seed,past=sig(old),study=SEAL,count=count(first),
         extra_state=0,width=WIDTH,inputs=SIZE,bound=GAP,course=n,
         start=raw_weights(first),batch=BATCH,steps=TOTAL,rate=RATE,beta1=BETAS[0],
         beta2=BETAS[1],decay=DECAY,clip=1.,order=proof(order(seed,n)),
         engine=str(torch.__version__),code={s:digest(Path(__file__).with_name(s+".py")) for s in
         ("consult_fit","consult_cases","consult_cell","consult_practice","lookback_run",
          "notepad_train","book_train")})


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=DECAY,betas=BETAS,foreach=False)


def advance(net,opt,old,x,expected,ids,step):
    opt.zero_grad(set_to_none=True)
    y=net(x[ids],old[ids])
    cost=F.cross_entropy(y,expected[ids])
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    grad={k:float(p.grad.norm()) for k,p in net.named_parameters()} if step in (1,2,100,110,TOTAL) else {}
    opt.step()
    return dict(step=step,cost=float(cost.detach()),size=float(norm),gradient=grad,weights=raw_weights(net),
           logits=proof(y.detach()),correct=int((y.argmax(1)==expected[ids]).sum()))


def train(out,cfg,mode,data):
    place=out/mode
    place.mkdir(exist_ok=True)
    if (place/"result.json").is_file():
        return restore(out,cfg,mode)[1]
    old,prev,now,target=data
    assert len(old)==cfg["course"] and target.shape==(len(old),)
    x=prev if mode=="delayed" else now
    net=model(cfg["seed"])
    opt=optimizer(net)
    assert raw_weights(net)==cfg["start"]
    assert torch.equal(net(x,old),old)
    rows=order(cfg["seed"],len(old))
    assert proof(rows)==cfg["order"]
    trail=[]
    start=time.monotonic()
    path=place/"resume100.pt"
    for j,idx in enumerate(rows,1):
        report=advance(net,opt,old,x,target,idx,j)
        trail.append(report)
        if j==1:
            assert report["gradient"]["direction.weight"]==0 and report["gradient"]["contact.weight"]>0
        if j==2:
            assert report["gradient"]["direction.weight"]>0
        if j==100 and not path.is_file():
            atomic(path,lambda f:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),
                   cfg=sig(cfg),arm=mode,position=100,rng=torch.get_rng_state()),f))
        if j==110:
            payload=torch.load(path,weights_only=True,map_location="cpu")
            assert payload["cfg"]==sig(cfg) and payload["arm"]==mode and payload["position"]==100
            twin=model(cfg["seed"])
            twin.load_state_dict(payload["net"])
            second=optimizer(twin)
            second.load_state_dict(payload["opt"])
            torch.set_rng_state(payload["rng"])
            follow=[advance(twin,second,old,x,target,rows[step-1],step) for step in range(101,111)]
            assert follow==trail[100:110]
            assert raw_weights(twin)==raw_weights(net)
            for p,q in zip(twin.parameters(),net.parameters(),strict=True):
                assert all(torch.equal(v,opt.state[q][k]) for k,v in second.state[p].items())
    dest=place/"parameters.f32"
    if not dest.is_file():
        weights(dest,net)
    assert raw_weights(net)==digest(dest)
    save(place/"training.json",trail)
    with torch.no_grad():
        q=net(x,old)
        accuracy=int((q.argmax(1)==target).sum())
        access=int((q.softmax(1).max(1).values>=THRESHOLD).sum())
    result=dict(cfg=sig(cfg),mode=mode,steps=TOTAL,weights=digest(dest),restart=digest(path),
             trail=digest(place/"training.json"),ten=sig(trail[100:110]),exact=accuracy,
             certain=access,elapsed=time.monotonic()-start)
    save(place/"result.json",result)
    print(mode,accuracy,len(target),round(result["elapsed"],2),flush=True)
    return restore(out,cfg,mode)[1]


def restore(out,cfg,mode):
    here=out/mode
    doc=read(here/"result.json")
    assert doc["cfg"]==sig(cfg) and doc["mode"]==mode
    assert doc["trail"]==digest(here/"training.json")
    assert doc["weights"]==digest(here/"parameters.f32")
    assert doc["restart"]==digest(here/"resume100.pt")
    steps=read(here/"training.json")
    assert len(steps)==doc["steps"]==TOTAL
    assert steps[-1]["weights"]==doc["weights"] and doc["ten"]==sig(steps[100:110])
    net=model(cfg["seed"])
    assign(here/"parameters.f32",net)
    assert raw_weights(net)==doc["weights"]
    return net.eval().requires_grad_(False),doc


def prepare(root,arm,seed):
    _,actor,bank,cfg,_=previous(root,arm,seed)
    training,names,old,layout=cases()
    assert sig(layout)==SEAL
    out=folder(root,arm,seed)
    out.mkdir(exist_ok=True)
    params=config(cfg,seed,arm)
    save(out/"settings.json",params)
    return out,actor,bank,params,training,names,old


def deploy(actor,out,cfg,mode):
    net,receipt=restore(out,cfg,mode)
    copydesk=copy.copy(actor.desk)
    copydesk.net=Consult(copydesk.net,net,mode).eval()
    assert not any(p.requires_grad for p in copydesk.net.parameters())
    return Retina(copydesk,True),receipt


def run(root,arm,i):
    out,actor,bank,cfg,training,_,_=prepare(root,arm,i)
    if (out/"trained.json").exists():
        for m in METHODS:
            deploy(actor,out,cfg,m)
        return
    before=raw_weights(actor.net.region)
    start=time.monotonic()
    data_path=out/"observations.pt"
    proof_path=out/"practice.json"
    if not data_path.exists():
        with torch.inference_mode():
            data,counts=examples(actor,bank,training)
            elapsed=time.monotonic()-start
            atomic(data_path,lambda p:torch.save(dict(cfg=sig(cfg),data=data,counts=counts,elapsed=elapsed),p))
    current=torch.load(data_path,map_location="cpu",weights_only=True)
    assert current["cfg"]==sig(cfg)
    data=current["data"]
    info=dict(cfg=sig(cfg),tape=digest(data_path),hashes=list(map(proof,data)),counts=current["counts"],
           seconds=current["elapsed"],lessons=sig(training))
    save(proof_path,info)
    print(arm,i,"evidence",round(info["seconds"],1),flush=True)
    fits={}
    for m in METHODS[::1 if i%2 else -1]:
        fits[m]=sig(train(out,cfg,m,data))
    assert raw_weights(actor.net.region)==before
    save(out/"trained.json",dict(params=sig(cfg),fits=fits,study=digest(proof_path)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    r=cli.parse_args()
    run(r.root,r.arm,r.seed)
