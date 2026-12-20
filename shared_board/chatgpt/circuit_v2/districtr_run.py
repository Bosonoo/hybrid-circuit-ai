"""Unlabelled exploration of buttons during the training response. Local CPU only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from district_world import BUTTONS,POWER,BATCH,DEVELOP,TEST_PAIRS,Scene,panel,practice,proof
from district_cell import ARMS,build,size
from book_train import arc,atomic,digest,setup,signature,store
from galley_tune import compare

CHECK=(100,400,800,1200,1400,1600)
INPUTS={
    "regular":"228a3820669cc692a93b4b739ce8148eac5f22c27fd8c53cff2000f0def53dc3",
    "long":"5c78ff5b1ac27c4ca06d2557f1998d78aa2517a5882e1f85382c907746c776eb",
    "isolated":"3c33d98c6e5dcf2118711757bbd8fe3088ee007cf39fe33ca49d1b7905e365ac",
    "added":"d44c78dcb2034abc92d6cb5d0cfa405e20cb53809c8ada5399930d06bf7034ab",
}


def code():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("district_cell","district_world","district_run","district_eval","districtr_run","galley_tune","book_train")}


def settings(arm,seed,net):
    assert all(proof(panel(name))==key for name,key in INPUTS.items())
    return dict(explore=867811,visits='600-1000 1400-1520',arm=arm,seed=seed,initial=compare(net),count=size(net),state=net.width,
        adjacency="gru" if net.gru else sha256(net.edge.numpy().astype("<i4").tobytes()).hexdigest(),
        batch=BATCH,steps=1600,pairs=TEST_PAIRS,at=1200,old=.25,action_weight=3,identity=.65,
        press=1,positive=12,warm=80,peak=.003,clip=1.,optimizer="AdamW",betas=[.9,.98],decay=.02,
        pixels=[64,36],cycle=1,exams=INPUTS,code=code(),engine=str(torch.__version__))


def directory(root,arm,seed):
    assert arm in ARMS and seed in (1,2,3)
    return root/("v2districtr"+arm+str(seed))


def exploration(seed,k):
    # Separate randomness from the world generator. Pair assignment, no labels.
    a,b=(600,1000) if k<=1200 else (1400,1520)
    count=round((BATCH//4)*np.clip((b-k)/(b-a),0,1))
    rng=np.random.default_rng([867811,seed,k])
    halves=rng.permutation(BATCH//2)
    guide=np.full(BATCH//2,-1,int)
    guide[halves[:count]]=np.arange(count)%2 ^ int(rng.integers(2))
    return np.repeat(guide,2)


def apply_guide(xy,output,guide,asking):
    # The camera reflects the real trajectory afterwards, including held pressure.
    use=(guide>=0)&asking
    mixed=output.copy()
    mixed[use,:2]=np.clip((BUTTONS[guide[use]]-xy[use])/POWER,-1.,1.)
    return mixed


def update(net,opt,seed,k):
    stage=practice(seed,k)
    guide=exploration(seed,k)
    cam=Scene(stage)
    v=net.initial(cam.n)
    synapses=net.matrix()
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"]=arc(k,1600,.003,80)
    move=[]
    scores=[]
    labels=[]
    motion=[]
    buttons=[]
    prompts=[]
    answers=[]
    for _ in range(cam.length):
        # Only a frame, existing weights and the live compartment state enter.
        y,raw,v=net(cam.frame(),v,synapses)
        step,press,query,answer=cam.lesson()
        move.append(y[:,:2])
        scores.append(raw[:,2])
        labels.append(raw[:,3:])
        motion.append(step)
        buttons.append(press)
        prompts.append(query)
        answers.append(answer)
        cam.apply(apply_guide(cam.xy,y.detach().numpy(),guide,query))
    valid=torch.from_numpy(np.stack(prompts))
    expected=torch.from_numpy(np.stack(answers))[valid]
    chosen=torch.stack(labels)[valid]
    delta=torch.stack(move)-torch.from_numpy(np.stack(motion))
    moving=F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.22,reduction="none").mean(-1)
    # Balance chase against the shorter keyboard segment.
    motor=.5*(moving[:cam.horizon].mean()+moving[cam.horizon:].mean())
    contact=F.binary_cross_entropy_with_logits(torch.stack(scores),torch.from_numpy(np.stack(buttons)),
                                              pos_weight=torch.tensor(12.))
    identity=F.cross_entropy(chosen,expected)
    loss=3.*motor+contact+.65*identity
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    vals=[float(x.detach()) for x in (motor,contact,identity,norm)]
    assert np.isfinite(vals).all()
    return dict(step=k,ticks=cam.length,visible=len(expected),right=int((chosen.argmax(1)==expected).sum()),
                motor=vals[0],pressure=vals[1],identity=vals[2],gradient=vals[3],weights=compare(net),
                scene=proof(stage),explore=int((guide>=0).sum()),positives=int(np.sum(buttons)),
                examples=int(np.sum(valid.numpy()&(guide[None,:]>=0))))


def fit(root,arm,seed,resume=False,stop=1600):
    setup("cpu",seed)
    net=build(arm,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.02,foreach=False)
    folder=directory(root,arm,seed)
    cfg=settings(arm,seed,net)
    mark=signature(cfg)
    receipt=folder/"settings.json"
    def restore(k):
        snap=torch.load(folder/f"save{k:04d}.pt",map_location="cpu",weights_only=True)
        assert snap["plan"]==mark and snap["step"]==k
        net.load_state_dict(snap["model"])
        assert compare(net)==snap["history"][-1]["weights"]
        opt.load_state_dict(snap["optimizer"])
        torch.set_rng_state(snap["random"])
        return snap
    if resume:
        assert json.loads(receipt.read_bytes())==cfg and not (folder/"result.json").exists()
        last=max(k for k in CHECK if (folder/f"save{k:04d}.pt").is_file())
        snap=restore(last)
        history=snap["history"]
        restart=snap["restart"]
        elapsed=snap["elapsed"]
    else:
        folder.mkdir()
        store(receipt,cfg)
        last=0
        history=[]
        restart={}
        elapsed=0.
    start=time.monotonic()
    assert stop in CHECK and last<=stop
    for k in range(last+1,stop+1):
        row=update(net,opt,seed,k)
        history.append(row)
        if k==110:
            restore(100)
            repeat=[update(net,opt,seed,j) for j in range(101,111)]
            assert history[-10:]==repeat
            restart=dict(exact=True,start=100,updates=10,signature=signature(repeat))
        since=time.monotonic()-start+elapsed
        if k in CHECK:
            saved=dict(step=k,model=net.state_dict(),optimizer=opt.state_dict(),random=torch.get_rng_state(),
                       plan=mark,history=history,restart=restart,elapsed=since)
            atomic(folder/f"save{k:04d}.pt",lambda p:torch.save(saved,p))
        if k in (1,110) or k%200==0:
            print(arm,seed,k,round(since,2),*[round(row[v],4) for v in ("motor","pressure","identity")],
                  row["right"],row["visible"],flush=True)
    if stop==1600:
        store(folder/"result.json",dict(plan=mark,history=history,restart=restart,
                                       seconds=time.monotonic()-start+elapsed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stop",type=int,choices=CHECK,default=1600)
    args=p.parse_args()
    fit(args.root,args.arm,args.seed,args.resume,args.stop)
