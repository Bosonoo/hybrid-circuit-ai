"""CA1. Last checkpoint only. All arms see byte-identical examples per seed."""
import sys
from pathlib import Path
import math
import time
from datetime import datetime, timezone
import hashlib
import argparse

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_data import practice, BATCH
from cascade_model import KINDS, make
from lessons import WORK, save_json, load_json

STEPS = 7200
PEAK = .006
ORDER = [k+str(s) for k in KINDS for s in (1,2,3)]


def clock():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def digest(model):
    h = hashlib.sha256()
    for k,v in sorted(model.items()):
        h.update(repr((k,str(v.dtype),tuple(v.shape))).encode())
        h.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def rate(i, steps):
    warm = min(1., (i+1)/240.)
    progress = max(0., (i-240)/(steps-240))
    return PEAK * warm * (.06 + .94*.5*(1. + math.cos(math.pi*progress)))


def feedhash(h, trial):
    h.update(repr(trial.x.shape).encode())
    h.update(trial.x.tobytes())
    h.update(trial.y.tobytes())


def fit(name, device="cpu", factory=make, tag="CA1", steps=STEPS, sampler=practice, allowed=ORDER):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert name in allowed
    seed = int(name[1])
    net = factory(name[0],seed).to(device)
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
    first = sampler(seed, 0)
    state = net.zero(torch.from_numpy(first.x[0]).to(device))
    meta = dict(name=name, tag=tag, started=clock(), batch=BATCH, peak=PEAK,
                state=sum(s[0].numel() for s in state if s is not None),
                total=sum(p.numel() for p in net.parameters()),
                model_parent=digest(net.state_dict()), device=device)
    opt = torch.optim.AdamW(net.parameters(),lr=PEAK,weight_decay=.001,
                            fused=(device=="cuda"))
    start = time.perf_counter()
    print(clock(),tag,name,0)
    for i in range(steps):
        r = sampler(seed,i)
        feedhash(h,r)
        x = torch.from_numpy(r.x).to(device)
        y = torch.from_numpy(r.y).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=device=="cpu")
        opt.param_groups[0]["lr"] = rate(i,steps)
        opt.step()
        if (i+1)%300==0:
            assert torch.isfinite(loss)
            print(clock(),tag,name,i+1,flush=True)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    meta.update(inputs=h.hexdigest(),updates=steps,model_hash=digest(net.state_dict()),
                seconds=round(time.perf_counter()-start,2),finished=clock())
    path = stem.with_suffix(".pt")
    tmp = path.with_suffix(".part")
    torch.save(dict(model=net.state_dict(),meta=meta),tmp)
    tmp.replace(path)
    save_json(side,meta)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    for n in a.names:
        fit(n,a.device)
