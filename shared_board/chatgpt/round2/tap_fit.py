"""K2. The only new targets are the taps of a simulated human demonstrator."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,unspell,words
from train import setup,clock,put
from project import Spoken
from pulse import count
from assemble import digest
from tap_model import Writing,Stream,load
from tap_book import Tutor,TYPE,PETS,times

STEPS = 10800
RATE = .0021
WARM = 180


def settings(device):
    setup(device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class Examples:
    def __init__(self,d,c,device):
        self.tutor = Tutor(d,c)
        self.table = torch.as_tensor(c.points(),device=device)
        self.device = device

    def sample(self,j,seed,h):
        rows,targets = self.tutor.make(j,seed)
        for item in (rows,targets):
            h.update(item.tobytes())
        q = self.table[torch.as_tensor(rows,device=self.device).long()]
        return q,torch.as_tensor(targets,device=self.device)


def read(net,q):
    # The language matrix and its voltage have no dependence on the
    # hand, dialogue output or picture. Use all earlier messages.
    with torch.no_grad():
        fixed = net.physical()
        state = net.start(len(q))
        if q.shape[1]>1:
            state = net.hear(q[:,:-1],None,fixed,True).state
        now = net.hear(q[:,-1:],state,fixed,True)
        voltage = net.activation(now.state.voltage,fixed[1])
    return net.incoming(q[:,-1],voltage,state.matrix)


def probabilities(net,q,total,past=12):
    base = net.start(len(q)).tap_voltage
    def run(g,d,v,k):
        event = d.new_zeros(len(d),k,1)
        event[:,0] = 1.
        return net.taps.run(g,d,v,event)
    # Truncated practice. Warm the limb on the previous message,
    # with no gradient there. At exam time it is never restarted.
    if q.shape[1]>1:
        with torch.no_grad():
            _,base = run(*read(net,q[:,:-1]),base,past)
    g,d = read(net,q)
    p,v = run(g,d,base,total)
    return p,v,g,d


def objective(net,sample):
    q,goal = sample
    p,_,_,_ = probabilities(net,q,goal.shape[1])
    wanted = p.gather(-1,goal[...,None]).squeeze(-1)
    return -((wanted+1.e-10).log()*(1.+6.*goal.ne(0))).mean()


def confirm_data(ex,c):
    # Independent reconstruction from the practice tokens, including every
    # occurrence of a repeated letter. Nothing from this check enters training.
    commands = {tuple(words(x.format(p=p))):p for x in TYPE for p in PETS}
    for seed in (1,2,3):
        for j in (0,489,830,1441,2160,4089,6702,7109,10799):
            raw,targets = ex.tutor.make(j,seed)
            other = ex.tutor.make(j,seed)
            assert all((a==b).all() for a,b in zip((raw,targets),other))
            for trial,goal in zip(raw,targets):
                text = [tuple(c.pool[w] for w in row if w) for row in trial]
                action = commands.get(text[-1])
                if action is None:
                    assert not goal.any()
                    continue
                current = {}
                for sentence in text[:3]:
                    pet, = [p for p in PETS if p in sentence or p+"'s" in sentence]
                    val, = [w for w in sentence if w.lower() not in c.inp and w.istitle()
                            and w in c.raw and c.raw[w]>=int(ex.tutor.values[0])]
                    current[pet] = val
                desired = current[action]
                where = times(len(desired))
                where = where[where<len(goal)]
                assert (goal.nonzero()[0]==where).all()
                assert unspell(goal[goal>0])==desired[:len(where)]


@torch.inference_mode()
def online(net,c,q):
    # Same truncation only in this practice calculation check. Verify
    # against the independent online path, including the earlier turn.
    net.eval()
    stream = Stream(net,c)
    for n in (1,3,q.shape[1]):
        u = q[:10,:n]
        p,v,g,d = probabilities(net,u,25)
        state = net.start(len(u))
        position = state.voltage.new_full((len(u),2),64.)
        for j in range(n):
            turn,eye = net.listen_once(u[:,j:j+1],state,None,stream.fixed,stream.command_fixed,
                                       stream.ink_fixed,None,None,stream.params,stream.layout)
            state = turn.state
            if j==n-1:
                torch.testing.assert_close(g,state.glyph,atol=.0007,rtol=.0007)
                torch.testing.assert_close(d,state.tap_drive,atol=.0005,rtol=.0005)
            if j>=n-2:
                observed = []
                for _ in range(12 if j!=n-1 else 25):
                    _,_,_,state,taps = net.event(state,position,eye,stream.motor_fixed,stream.visual)
                    observed.append(taps)
        torch.testing.assert_close(p,torch.stack(observed,1),atol=.001,rtol=.001)
        torch.testing.assert_close(v,state.tap_voltage,atol=.002,rtol=.002)
    net.tap_fixed = None


def check(ex,c,device,source,artificial=False):
    confirm_data(ex,c)
    for arm in "CG":
        if artificial:
            net = Writing(arm,c,1).to(device)
        else:
            net,prior = load(arm+"1",c,device,source,True)
            assert sum(p.numel() for p in net.parameters())==prior["total"]+count(net)
        sample = ex.sample(3741,1,hashlib.blake2b())
        loss = objective(net.train(),sample)
        assert loss.isfinite()
        loss.backward()
        for k,p in net.named_parameters():
            assert p.requires_grad==k.startswith("taps.")
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None
        online(net,c,sample[0])
        print(arm,"artificial" if artificial else source,count(net),
              "timed examples, gradients and online calculation checked",flush=True)


def fit(name,c,ex,device,source,tag="K2",total=STEPS,rate=RATE,new=True):
    seed = int(name[1])
    stem = tag+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print("already trained",name)
        return
    net,prior = load(name,c,device,source,new)
    net.train()
    parent = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    assert digest(parent["model"])==prior["model_hash"]
    meta = dict(started=clock(),name=name,previous=source,parent=prior["practice"],
                model_parent=prior["model_hash"],total=sum(v.numel() for v in net.parameters()),
                trainable=count(net),state=sum(v.numel() for v in net.start(1)),updates=0,milestones=[])
    print(clock(),stem,meta["trainable"],flush=True)
    groups = {}
    for k,v in net.named_parameters():
        assert v.requires_grad==k.startswith("taps.")
        if v.requires_grad:
            factor = 4.6 if k.endswith((".pair",".logit_g",".rest")) else 1.
            groups.setdefault(factor,[]).append(v)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=rate,weight_decay=.0007,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    start = time.perf_counter()
    cumulative = 0.
    assert total%300==0
    for j in range(total):
        lr = rate*min(1.,(j+1)/WARM)*(.025+.4875*(1.+math.cos(math.pi*j/total)))
        for group in opt.param_groups:
            group["lr"] = lr*group["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net,ex.sample(j,seed,h))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.taps.parameters(),1.25)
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
                assert all(torch.equal(v,weights[k].cpu()) for k,v in parent["model"].items()
                           if not k.startswith("taps."))
                meta["model_hash"] = digest(weights)
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="J2")
    a = ap.parse_args()
    settings(a.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ex = Examples(d,c,a.device)
    if a.names in (["check"],["fixture"]):
        check(ex,c,a.device,a.source,a.names==["fixture"])
    else:
        for name in a.names:
            assert name in [x+y for x in "CG" for y in "123"]
            fit(name,c,ex,a.device,a.source)
