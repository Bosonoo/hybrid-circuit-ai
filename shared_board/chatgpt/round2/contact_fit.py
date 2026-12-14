"""J2. Pressure, motion and endpoint targets. No click-class or permission labels."""
from pathlib import Path
import argparse
import hashlib
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from project import Spoken
from train import setup,clock,put
from assemble import digest
from compose_model import Joined
from contact_model import MouseStream,load,count,sizes,DRIVES,EVENT
from contact_book import Tutor,TICKS,BATCH
from direct_fit import endpoint
from pulse import count as active_count

STEPS = 6300


class Examples:
    def __init__(self,d,c,device):
        self.device = device
        self.course = Tutor(d,c)
        self.table = torch.as_tensor(c.points(),device=device)

    def sample(self,j,seed,h):
        indices,sc,shown,xy,active,velocity,pressure = self.course.examples(j,seed)
        for v in (indices,*sc,shown,xy,active,velocity,pressure):
            h.update(v.tobytes())
        put = lambda x:torch.as_tensor(x,device=self.device)
        rgb = sc.raster(np.ones((BATCH,3),bool),self.device)
        q = self.table[put(indices).long()]
        return q[:,None],rgb,put(shown),put(xy),put(active),put(velocity),put(pressure)


def unpack(net,q,rgb,shown,xy):
    # The parent is frozen. Observe the actual display on the first tick.
    # The two constant displays are observed once in the same drive because
    # the spectral response has no previous-frame dependence.
    initial = rgb*shown[:,0,None,None]
    n = len(q)
    with torch.no_grad():
        fixed = net.command.physical()
        turn,_ = Joined.listen_once(net,q,net.start(n),initial,net.physical(),fixed,
                                    net.ink.units.physical())
        st = turn.state
        z = net.activation(st.intention,fixed)+st.influence
    target,excite,level = net.pressure.command(net,q[:,0],z)
    proposal = st.influence+level*(target-z)
    drive = net.to_hand(net.activation(st.intention,fixed)+proposal)
    glass = net.hand.sense(rgb,drive)
    dark = net.hand.sense(None,drive)
    centre = torch.where(shown[:,:,None],glass.point[:,None],dark.point[:,None])
    mass = torch.where(shown[:,:,None],glass.appearance[:,None,3:],dark.appearance[:,None,3:])
    delta = centre-xy
    request = glass.request[:,None]
    change = drive.new_zeros(n,xy.shape[1],1)
    change[:,0] = 1.
    pressure,last = net.pressure.force(net.hand,delta,mass,request,excite[:,None],change)
    pen = torch.lerp(st.program[:,:xy.shape[1],4],pressure,level)
    gates = torch.cat(((delta[...,None]/net.hand.gains).tanh().flatten(-2),
                       (2*mass-1).expand(-1,-1,8),request.expand(-1,xy.shape[1],8)),2)
    states,final = net.hand.cells(gates)
    speed = net.hand.movement(states)
    move,velocity = speed[:,:,0],6.*speed[:,:,1:].tanh()
    return drive,pen,move,velocity,level,proposal,excite,last,final,st


def objective(net,sample):
    q,rgb,shown,xy,active,v,contact = sample
    drive,pen,move,velocity,level,*_ = unpack(net,q,rgb,shown,xy)
    # Slow, held and off-display moments all count. No target for selecting
    # a word, placing a contact drive or activating a particular population.
    weight = 1.+2./(1.+v.square().sum(-1))
    dist = (velocity-v).square().mean(-1)
    loc = endpoint(drive,rgb,xy,active)
    aim = F.binary_cross_entropy_with_logits(move,active)
    loss = F.binary_cross_entropy_with_logits(3.*pen,contact,reduction="none")
    press = (loss*(1.+16.*contact)).mean()
    speed = (dist*weight).mean()/36.
    # Discourage changing the old drive except when it helps the task.
    return 1.25*loc+.75*aim+10.*speed+3.*press+.065*level.mean()


def check(ex,c,device,source):
    sizes_ = []
    for arm in "CG":
        net,prior = load(arm+"1",c,device,source,True)
        sizes_.append((active_count(net),sum(v.numel() for v in net.parameters())))
        assert sizes_[-1][0]==count(arm,*sizes(arm))==sizes_[-1][1]-prior["total"]
        extra = net.pressure.r+DRIVES+1
        assert sum(x.numel() for x in net.start(1))==prior["state"]+extra
        h,g = hashlib.blake2b(),hashlib.blake2b()
        a = ex.sample(3800,1,h)
        ex.sample(3800,1,g)
        assert h.digest()==g.digest()
        loss = objective(net.train(),a)
        assert loss.isfinite().all()
        loss.backward()
        for k,p in net.named_parameters():
            assert p.requires_grad==k.startswith("pressure.")
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None
        with torch.inference_mode():
            # Compare new signals and pressure on the exact taught poses.
            # Earlier drawing and retinal signals are left alone at runtime.
            system = MouseStream(net.eval(),c)
            q,rgb,shown,xy = (v[:16] for v in a[:4])
            full = unpack(net,q,rgb,shown,xy)
            drive,pen,move,velocity,level,proposal,excite,last,final,base = full
            x = rgb*shown[:,0,None,None]
            t,eye = net.listen_once(q,net.start(len(q)),x,system.fixed,system.command_fixed,
                                    system.ink_fixed,None,None,system.params,system.layout)
            st = t.state
            torch.testing.assert_close(st.influence,proposal,atol=.0005,rtol=.001)
            torch.testing.assert_close(st.motion[:,net.hand.width:net.hand.width+DRIVES],excite)
            torch.testing.assert_close(t.context,Joined.listen_once(
                net,q,net.start(len(q)),x,system.fixed,system.command_fixed,
                system.ink_fixed,None,None,system.params,system.layout)[0].context)
            free = st.link[:,0]==0.
            assert free.any()
            for i in range(TICKS):
                eye = net.sense(st,rgb*shown[:,i,None,None],system.command_fixed)
                m,v,p,st = net.event(st,xy[:,i],eye,system.motor_fixed,system.visual)
                for actual,gold in ((p[free],pen[free,i]),(v[free],velocity[free,i]),(m[free],move[free,i])):
                    torch.testing.assert_close(actual,gold,atol=.001,rtol=.001)
            torch.testing.assert_close(st.motion[:,-net.pressure.r:],last,atol=.001,rtol=.001)
            torch.testing.assert_close(st.motion[free,:net.hand.width],final[free],atol=.001,rtol=.001)
        print(arm,sizes_[-1],"additional state",extra,"gradient and online comparison checked")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes_))


def fit(name,c,ex,device,source,tag="J2",total=STEPS,rate=.0019,
        loader=load,purpose=objective,start_new=True):
    seed = int(name[1])
    stem = tag+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print("already trained",name)
        return
    net,prior = loader(name,c,device,source,start_new)
    net.train()
    before = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    assert digest(before["model"])==prior["model_hash"] and before["meta"]==prior
    meta = dict(started=clock(),name=name,previous=source,parent=prior["practice"],
                model_parent=prior["model_hash"],total=sum(v.numel() for v in net.parameters()),
                trainable=active_count(net),state=sum(v.numel() for v in net.start(1)),
                updates=0,milestones=[])
    assert meta["trainable"]==count(name[0],*sizes(name[0]))
    print(clock(),stem,meta["trainable"],flush=True)
    grouped = {}
    for k,v in net.named_parameters():
        assert v.requires_grad==k.startswith("pressure.")
        if v.requires_grad:
            scale = 4.6 if k.endswith((".pair",".logit_g",".rest")) else 1.
            grouped.setdefault(scale,[]).append(v)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in grouped.items()],
                            lr=rate,weight_decay=.0007,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    start = time.perf_counter()
    cumulative = 0.
    assert total%300==0
    for j in range(total):
        lr = rate*min(1.,(j+1)/180.)*(.025+.4875*(1.+math.cos(math.pi*j/total)))
        for g in opt.param_groups:
            g["lr"] = lr*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = purpose(net,ex.sample(j,seed,h))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.pressure.parameters(),1.25)
        opt.step()
        cumulative = cumulative+loss.detach()
        if (j+1)%300==0:
            mean = round(float(cumulative)/300.,8)
            assert math.isfinite(mean)
            cumulative = 0.
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),
                        elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(step=j+1,loss=mean))
            if j+1==total:
                weights = net.state_dict()
                assert all(torch.equal(x,weights[k].cpu()) for k,x in before["model"].items()
                           if not k.startswith("pressure."))
                meta["model_hash"] = digest(weights)
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="Z1")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    setup(opt.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ex = Examples(d,c,opt.device)
    if opt.names==["check"]:
        check(ex,c,opt.device,opt.source)
    else:
        for name in opt.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ex,opt.device,opt.source)
