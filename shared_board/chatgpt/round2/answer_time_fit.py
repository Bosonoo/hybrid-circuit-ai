"""CP1R. Give a single colour when ready. No time target or feedback."""
from pathlib import Path
import sys
import time
import hashlib
import argparse
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_pulse_fit import make as start,initial as root,practice as world,ARMS,NAMES,STEPS
from cascade_model import Control
from cascade_data import Trial,BATCH
from cascade_fit import PEAK,rate,digest,clock,feedhash
from lessons import WORK,save_json,load_json

TAG = "CP1R"


def practice(seed,step):
    trial = world(seed,step)
    rng = np.random.default_rng([538192,seed,step])
    missing = rng.permutation(BATCH)<BATCH//4
    blanks = int(rng.integers(6,13))
    at = trial.start
    seq = np.zeros((at+1+blanks,*trial.x.shape[1:]),dtype=trial.x.dtype)
    seq[:at+1] = trial.x[:at+1]
    seq[at,missing] = 0.
    return Trial(seq,np.where(missing,3,trial.y),at,at)


def make(a,s,factory=start):
    net = factory(a,s)
    head = nn.Linear(net.width,4)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.weight[:3].copy_(net.answer.weight)
        head.bias[:3].copy_(net.answer.bias)
    net.answer = head
    return net


def sequence(net,x):
    # Apply exactly the same four output weights at every time.
    if isinstance(net,Control):
        return net.answer(net.rnn(x)[0])
    p = net.physical()
    state = net.zero(x[0])
    volts = []
    for e in net.drive(x).unbind():
        state = net.step(state,e,p)
        volts.append(state[0])
    return net.read((torch.stack(volts),None),p)


def loglik(logits,y):
    blank = logits[:,:,3]
    no_answer = (blank-logits.logsumexp(-1)).sum(0)
    named = logits.gather(-1,y[None,:,None].expand(len(logits),-1,1)).squeeze(-1)
    adjustment = (named-blank).logsumexp(0)
    return no_answer+torch.where(y<3,adjustment,0.)


def objective(logits,y):
    return -loglik(logits,y).mean()


def fit(name,device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert name in NAMES
    seed = int(name[1])
    tag,steps = TAG,STEPS
    net = make(name[0],seed).to(device)
    WORK.mkdir(parents=True,exist_ok=True)
    stem = WORK/(tag+"_"+name)
    side = WORK/(stem.name+"_train.json")
    if side.exists():
        data = load_json(side)
        assert data["updates"]==steps and stem.with_suffix(".pt").exists()
        print(name,"already complete")
        return
    assert not stem.with_suffix(".pt").exists()
    h = hashlib.blake2b(digest_size=12)
    first = practice(seed, 0)
    state = net.zero(torch.from_numpy(first.x[0]).to(device))
    meta = dict(name=name, tag=tag, started=clock(), batch=BATCH, peak=PEAK,
                state=sum(s[0].numel() for s in state if s is not None),
                total=sum(p.numel() for p in net.parameters()),
                model_parent=digest(net.state_dict()), device=device,
                source=digest(start(name[0],seed).state_dict())[:32])
    opt = torch.optim.AdamW(net.parameters(),lr=PEAK,weight_decay=.001,
                            fused=(device=="cuda"))
    began = time.perf_counter()
    print(clock(),tag,name,0)
    for i in range(steps):
        r = practice(seed,i)
        feedhash(h,r)
        x = torch.from_numpy(r.x).to(device)
        y = torch.from_numpy(r.y).to(device)
        opt.zero_grad(set_to_none=True)
        loss = objective(sequence(net,x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=device=="cpu")
        opt.param_groups[0]["lr"] = rate(i,steps)
        opt.step()
        if (i+1)%300==0:
            assert torch.isfinite(loss)
            print(clock(),tag,name,i+1,flush=True)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    meta.update(inputs=h.hexdigest(),updates=steps,model_hash=digest(net.state_dict()),
                seconds=round(time.perf_counter()-began,2),finished=clock())
    path = stem.with_suffix(".pt")
    tmp = path.with_suffix(".part")
    torch.save(dict(model=net.state_dict(),meta=meta),tmp)
    tmp.replace(path)
    save_json(side,meta)


def check(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    # Sum the actual categorical probabilities of the allowed utterances.
    torch.manual_seed(7)
    logits = torch.randn(6,4,4,device=device,dtype=torch.float64,requires_grad=True)
    probs = logits.softmax(-1)
    y = torch.arange(4,device=device)
    brute = []
    at = torch.arange(len(logits),device=device)
    for j in range(4):
        total = 0.
        for i in range(1 if j==3 else len(logits)):
            event = torch.full_like(at,3)
            event[i] = j
            total = total+probs[at,j,event].prod()
        brute.append(total)
    full = torch.stack(brute).log()
    fast = loglik(logits,y)
    torch.testing.assert_close(fast,full)
    torch.testing.assert_close(torch.autograd.grad(full.sum(),logits)[0],torch.autograd.grad(fast.sum(),logits)[0])
    for seed in (1,2,3):
        nets = [make(a,seed) for a in ARMS]
        sizes = [sum(w.numel() for w in m.parameters()) for m in nets]
        assert max(sizes)/min(sizes)<1.02
        assert digest(nets[0].state_dict())==digest(nets[1].state_dict())
        for net,a in zip(nets,ARMS):
            orig = start(a,seed)
            assert torch.equal(net.answer.weight[:3],orig.answer.weight)
            assert torch.equal(net.answer.bias[:3],orig.answer.bias)
            assert not net.answer.weight[-1].any() and net.answer.bias[-1]==0
            for k,v in orig.state_dict().items():
                if not k.startswith("answer."):
                    assert torch.equal(v,net.state_dict()[k])
            net.to(device)
            for i in (0,1801,4510,17999):
                t = practice(seed,i)
                prior = world(seed,i)
                sel = t.y<3
                assert sel.sum()==72 and np.array_equal(t.y[sel],prior.y[sel])
                assert 6<=len(t.x)-1-t.start<=12
                assert np.array_equal(t.x[:t.start],prior.x[:t.start])
                assert np.array_equal(t.x[t.start,sel],prior.x[t.start,sel])
                assert not t.x[t.start:,~sel].any() and not t.x[t.start+1:].any()
                x = torch.from_numpy(t.x).to(device)
                logits = sequence(net,x)
                assert logits.shape==(*x.shape[:2],4)
                net.zero_grad(set_to_none=True)
                loss = objective(logits,torch.from_numpy(t.y).to(device))
                loss.backward()
                assert torch.isfinite(loss) and all(w.grad is not None and torch.isfinite(w.grad).all()
                                                    for w in net.parameters())
                with torch.inference_mode():
                    p,state = net.physical(),net.zero(x[0])
                    for e,score in zip(net.drive(x),logits):
                        state = net.step(state,e,p)
                        torch.testing.assert_close(net.read(state,p),score,rtol=.0005,atol=.0001)
    print("Likelihood, gradients, starting rows, all histories and emissions checked",device,sizes)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=(*NAMES,"check"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.names==["check"]:
        check(a.device)
    else:
        for n in a.names:
            fit(n,a.device)
