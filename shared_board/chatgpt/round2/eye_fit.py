"""E1. Only the teacher reads a simulator guide. The pupil sees luminance and its own gaze."""
import sys
import hashlib
import math
import time
from pathlib import Path
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,WORK,load_json,save_json
from v10_world import referee
from retina import Observer,Watch,PAST
from train import clock,setup,put
from pulse import count

UPDATES,BATCH,LIBRARY = 6400,512,18432
STEP = 1.50


class Scenes:
    """Generate with the published simulator. No rings. Keep examples in RAM only."""
    def __init__(self,vd,seed,device,n=LIBRARY):
        rng = np.random.default_rng([116100,seed])
        self.n = n
        kinds = [k for k in vd.SHAPES if k!="ring"]
        assert len(kinds)==6
        paths = np.empty((n,512,2),np.float32)
        lengths = np.empty(n,np.float32)
        image = np.empty((n,128,128),np.uint8)
        hand = np.empty((n,2),np.float32)
        w = vd.DrawWorld(rng)
        for i in range(n):
            g = vd.place(rng,kinds[i%6])
            w.guide = g
            w.pos = rng.uniform(2.,125.,2)
            hand[i] = w.pos
            image[i] = np.rint(20.*w.render()).astype(np.uint8)
            l = len(g.dense)
            paths[i,:l] = g.dense
            paths[i,l:] = g.end
            lengths[i] = g.L
        self.h = hashlib.blake2b(digest_size=12)
        for x in (paths,lengths,image,hand):
            self.h.update(x.tobytes())
        self.bank = self.h.hexdigest()
        self.device = device
        self.paths,self.lengths,self.frames = [torch.from_numpy(x).to(device) for x in (paths,lengths,image)]
        self.sites = torch.arange(128,device=device,dtype=torch.float32)
        self.order = torch.arange(PAST+1,device=device,dtype=torch.float32)

    def at(self,ix,arc):
        # Linear interpolation of the dense V10 demonstration. The very last
        # fraction of a pixel is clamped to the recorded end.
        t = 4.*arc.clamp_min(0.)
        lo = t.long()
        while ix.ndim<lo.ndim:
            ix = ix[...,None]
        return torch.lerp(self.paths[ix,lo],self.paths[ix,lo+1],(t-lo)[...,None])

    def batch(self,seed,j):
        rng = np.random.default_rng([14511,seed,j])
        n = BATCH
        ix = rng.integers(self.n,size=n,dtype=np.int64)
        random = rng.random((n,5),dtype=np.float32)
        noise = rng.standard_normal((n,PAST+1,2),dtype=np.float32)
        for x in (ix,random,noise):
            self.h.update(x.tobytes())
        ids,u,z = [torch.from_numpy(x).to(self.device,non_blocking=True) for x in (ix,random,noise)]
        length = self.lengths[ids]
        dist = length*u[:,0]
        dist[:72] = 0.
        dist[72:200] = (length[72:200]-3.*u[72:200,1]).clamp_min(0.)
        dist[200:240] = length[200:240]
        step = STEP+.36*(u[:,2]-.5)
        ages = (dist[:,None]-self.order*step[:,None]).clamp_min(0.)
        start = self.paths[ids,0]
        pos = self.at(ids,ages)
        # First fixes have dot quantization. Older fixes are perturbed too.
        sigma = (.08+.55*u[:,3].square())[:,None,None]
        pos += sigma*z
        origin = start.round()+.12*z[:,0]
        pos = torch.where((ages==0)[:,:,None],origin[:,None],pos)
        end = self.paths[ids,-1]
        aim = torch.minimum(length,dist+STEP)
        goal = torch.where((length<=dist+STEP)[:,None],end,self.at(ids,aim))
        move = goal-pos[:,0]
        stop = ((length-dist<1.05)&((end-pos[:,0]).norm(dim=1)<1.28)).float()[:,None]
        # A quarter of the detector's examples have the cursor over the
        # initial contact. A second quarter are plain with cursor only.
        raw = self.frames[ids].float()*.05
        m = 64
        view = raw[:m].clone()
        t = self.sites
        dot = start[m//2:3*m//4].round()
        hidden = ((t[None,:,None]-dot[:,1,None,None]).abs()<=1)&((t[None,None]-dot[:,0,None,None]).abs()<=1)
        view[m//2:3*m//4].masked_fill_(hidden,.95)
        view[3*m//4:] = torch.maximum(view[3*m//4:],view.new_tensor(.5))
        target = self.order.new_ones(m,1)
        target[3*m//4:] = 0.
        return (raw,view,start[:m//2],target,pos,move,stop)


def losses(net,batch):
    raw,view,initial,target,pos,move,stop = batch
    see = net.retina
    _,point,odds = see.locate(view)
    aim = F.smooth_l1_loss(point[:len(initial)],initial)
    present = F.binary_cross_entropy_with_logits(odds,target)
    contrast = raw.mean((1,2),keepdim=True)-raw
    delta,release = see.steer(contrast,pos)
    steer = ((delta-move).square()*(1.-stop)).mean()
    leave = F.binary_cross_entropy_with_logits(release,stop)
    return torch.stack((aim,present,steer,.45*leave))


def fit(name,c,bank,device):
    key = f"E1_{name}"
    if (WORK/(key+".pt")).exists():
        print("Already complete",key)
        return
    seed = int(name[1])
    bank.h = hashlib.blake2b(digest_size=12)
    model = Observer(name[0],c,seed).to(device)
    model.train()
    meta = dict(name=name,started=clock(),updates=0,trainable=count(model),
                total=sum(p.numel() for p in model.parameters()),milestones=[],bank=bank.bank,
                cases=bank.n,hold="ring",local=BATCH)
    st = model.start(1)
    meta["state"] = sum(p.numel() for p in st[:-1])+sum(p.numel() for p in st.optic)
    print(clock(),key,flush=True)
    groups = {}
    for k,p in model.retina.named_parameters():
        scale = 4. if k.endswith((".pair",".rest",".logit_g")) else 1.
        if k in ("sensitivity","threshold"):
            scale = 6.
        groups.setdefault(scale,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=.002,weight_decay=.002,fused=device=="cuda")
    start = time.perf_counter()
    avg = torch.zeros(4,device=device)
    for j in range(UPDATES):
        rate = .002*min(1.,(j+1)/100.)*(.06+.47*(1.+math.cos(math.pi*j/UPDATES)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = losses(model,bank.batch(seed,j))
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.retina.parameters(),1.)
        opt.step()
        avg += loss.detach()
        if (j+1)%400==0:
            m = (avg/400).tolist()
            assert all(map(math.isfinite,m))
            meta.update(ended=clock(),updates=j+1,practice=bank.h.hexdigest(),elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(update=j+1,losses=[round(z,9) for z in m]))
            avg.zero_()
            if j+1==UPDATES:
                put(model,key,meta)
            save_json(WORK/f"{key}_train.json",meta)
            print(clock(),key,j+1,flush=True)


def checks(vd,c,device):
    bank = Scenes(vd,1,device,n=96)
    batch = bank.batch(1,500)
    counts = []
    for a in "CG":
        net = Observer(a,c,1).to(device)
        tracked = torch.load(WORK/f"M1_{a}1.pt",map_location="cpu",weights_only=True)
        assert all(torch.equal(net.state_dict()[k].cpu(),v) for k,v in tracked["model"].items())
        net.train()
        losses(net,batch).sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0
                   for p in net.retina.parameters())
        counts.append([count(net),sum(p.numel() for p in net.parameters())])
        with torch.inference_mode():
            agent = Watch(net.eval(),c)
            pos = torch.zeros(4,2,device=device)
            blank = torch.full((4,128,128),.5,device=device)
            turn,eye = agent.observe(["Hi."]*4)
            state = turn.state
            m,v,p,other = agent.look(pos,state,blank)
            r,s,q,_ = agent.advance(pos,state)
            torch.testing.assert_close(m,r)
            torch.testing.assert_close(v,s)
            torch.testing.assert_close(p,q)
            assert other.optic.age.eq(0).all()
            for _ in range(45):
                m,v,p,other = agent.look(pos,other,batch[0][:4])
            assert other.optic.age.eq(45).all()
    assert all(abs(i/j-1.)<.01 for i,j in zip(*counts))
    print("Both arms, paired frames, complete gradients, M1 identity and blank and visual steps checked.",counts)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    vd = referee()
    c = Codec(load_json(WORK/"practice.json"))
    if args.names==["check"]:
        checks(vd,c,args.device)
    else:
        for s in "123":
            names = [a+s for a in "CG" if a+s in args.names and not (WORK/f"E1_{a+s}.pt").exists()]
            if names:
                print(clock(),"generate",s,flush=True)
                bank = Scenes(vd,int(s),args.device)
                for name in names:
                    fit(name,c,bank,args.device)
                del bank
