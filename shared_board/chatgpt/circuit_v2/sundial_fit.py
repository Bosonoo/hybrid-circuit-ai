"""SUNDIAL. Fit 32 live values. Rebuild every history from public generators."""
from pathlib import Path
import argparse
from hashlib import sha256
import time
import io
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,weights,store,setup,count
from quarters_train import raw_weights
from sundial_cell import Cell,ARMS,WIDTH,DIM,OUT,OMEGA
from sundial_world import SALT,TEST,BATCH,STEPS,course,panel,sign,seal,code,PANELS
from frieze_fit import receipt
from caravan_train import load

LOCK="1c2a0907a1d77e534f31fc7319485fbcb9262e3083390fc37ccf2a84c7de6b48"
INITIAL=7281523
RATE=.003
DECAY=.01
AGE=6.
BETA=.020


def new(arm,i):
    torch.manual_seed(INITIAL+i)
    return Cell(arm)


def settings(arm,i):
    sample=new(arm,i)
    return dict(seed=i,arm=arm,states=WIDTH,sense=DIM,outputs=OUT,count=count(sample),
        initial=raw_weights(sample),initial_seed=INITIAL,salt=SALT,held=TEST,rate=RATE,decay=DECAY,
        batch=BATCH,steps=STEPS,panels=list(PANELS),clip=1.,age=AGE,beta=BETA,omega=list(OMEGA),
        device="cpu",engine=str(torch.__version__),seal=LOCK,
        code={k:receipt(k) for k in ("sundial_cell","sundial_world","sundial_fit")})


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=DECAY)


def update(net,opt,data):
    opt.zero_grad(set_to_none=True)
    all_values,final=net(data.light)
    out=all_values[data.valid]
    classes=out[:,:18].reshape(-1,6)
    target=data.goal[data.valid].flatten()
    words=F.cross_entropy(classes,target)
    time=F.smooth_l1_loss(out[:,18:],data.time[data.valid].float()/1000.,beta=BETA)
    loss=words+AGE*time
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss.item(),word=words.item(),time=time.item(),norm=grad.item(),
                top=int((classes.argmax(1)==target).sum()),n=target.numel(),max=float(final.detach().abs().max()))


def snapshot(z):
    buf=io.BytesIO()
    torch.save(z,buf)
    buf.seek(0)
    return torch.load(buf,weights_only=True,map_location="cpu")


def train(arm,i):
    model=new(arm,i)
    opt=optimizer(model)
    before=time.monotonic()
    results=[]
    restarts=[]
    trips=sha256()
    for k in range(1,STEPS+1):
        data=course(i,k)
        trips.update(code(data).encode())
        loss=update(model,opt,data)
        results.append(dict(step=k,**loss))
        if k==100:
            saved=snapshot((model.state_dict(),opt.state_dict(),torch.get_rng_state()))
            twin=new(arm,i)
            twin.load_state_dict(saved[0])
            alt=optimizer(twin)
            alt.load_state_dict(saved[1])
            torch.set_rng_state(saved[2])
        if 100<k<=110:
            assert update(twin,alt,data)==loss
            for p,q in zip(model.parameters(),twin.parameters(),strict=True):
                assert torch.equal(p,q)
                a,b=opt.state[p],alt.state[q]
                assert set(a)==set(b) and all(torch.equal(a[n],b[n]) for n in a)
            restarts.append(k)
        if k in (1,110,600,STEPS):
            print(arm,i,k,round(loss["loss"],4),round(time.monotonic()-before,1),flush=True)
    return model,dict(seconds=time.monotonic()-before,updates=results,restart=restarts,course=trips.hexdigest())


@torch.no_grad()
def assess(net,data):
    t=time.monotonic()
    all_vals,e=net(data.light)
    j=all_vals.size(1)//2
    before,s=net(data.light[:,:j])
    left,tail=net(data.light[:,j:],s)
    right,other=net(data.light[:,j:],snapshot(s))
    assert torch.equal(left,right) and torch.equal(tail,other)
    delta=float(max((all_vals-torch.cat((before,left),1)).abs().max(),(e-tail).abs().max()))
    assert delta<=1.e-5
    # Swap the cue, never an action or stored label. Scene after calibration
    # is unchanged and both members of the pair are in the independent panel.
    twin=data.light.clone()
    twin[:,0,1].neg_()
    switch=net(twin)[0][:,-1]
    opposite=all_vals[torch.arange(len(twin))^1,-1]
    assert torch.equal(switch,opposite)
    pred=all_vals[:,-1,:18].reshape(-1,3,6).argmax(2)
    age=all_vals[:,-1,18:]*1000
    assert torch.isfinite(all_vals).all()
    return dict(sample=code(data),seconds=time.monotonic()-t,frames=all_vals.size(1),
      n=len(pred),elapsed=int(data.clock[0,-1]),visible=pred.tolist(),age=age.tolist(),
      restored=j,max_delta=delta,swap=len(twin),final=code([e]))


def execute(root,seed,arm):
    setup("cpu",INITIAL+seed)
    assert seal()==LOCK
    path=root/("v2sundial"+arm+str(seed))
    path.mkdir(exist_ok=True)
    config=path/"settings.json"
    spec=settings(arm,seed)
    if not config.exists():
        store(config,spec)
    assert load(config)==spec
    out=path/"fit.json"
    file=path/"final.f32"
    if not out.exists():
        model,meta=train(arm,seed)
        if not file.exists():
            weights(file,model)
        assert digest(file)==raw_weights(model)
        store(out,dict(sha=digest(file),config=sign(spec),**meta))
    else:
        from book_train import assign
        model=new(arm,seed)
        assign(file,model)
    info=load(out)
    assert info["config"]==sign(spec) and info["sha"]==digest(file)==raw_weights(model)
    model.eval()
    for task in PANELS:
        dest=path/(task+".json")
        if not dest.exists():
            store(dest,dict(source=digest(out),**assess(model,panel(task))))
        assert load(dest)["source"]==digest(out)
    print(arm,seed,digest(file),"verified",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("arm",choices=ARMS)
    execute(**vars(cli.parse_args()))
