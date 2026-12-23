"""SEAFOLD. One direct language port, executable from numerical inputs alone.

No filesystem input beyond the selected study directory and reviewed modules.
This program does not provision a worker, accept credentials or make network calls.
"""
from pathlib import Path
import sys
import math
import json
import os
import time
import hashlib
import shutil
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refrain_cell import Refrain
from longview_cell import Longview
from scriptorium_cell import Writer

COURSES=("aligned","shuffled")
HOLD=("common","novel")
BATCH,TICKS,STEPS=16,224,360
AMOUNT,CHANGE=52464160,4524288
SEED=8064257
PARENTS=("ff408c5c810c77481daae03eafe5ba7723e891923d12897c8672c1115e6adb83",
         "81978a97a1ef34fcce98eb71a3dd5bd0187bc4382fa0322567ee8b071dcd82d6",
         "ddc6cab4947b65b1386103c4135f5ce7c857773409c90d6cccdb0af7f820f105")
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
PLAN="f656f05762945d34afce7030092585d07e071d1b70c92bed6beb644b432b61be"
PROBES="3d17a1a630217141e4447c072e88e2861ec203d89fa376be3938819928208d10"
SOURCE=("book_cell","book_scan","book_rivet","book_pledge","book_affix","book_pin",
        "book_cadenza","book_duet","book_glint","refrain_cell","longview_cell","authorship_cell",
        "scriptorium_cell","seafold_wire","seafold_trial","seafold_read")
ONLY=b'COURSES=("open","early")\nWIDTH=128\nTAU=4.\n'


def digest(p):
    with p.open("rb") as f:
        b=hashlib.sha256()
        for q in iter(lambda:f.read(1<<20),b""):
            b.update(q)
        return b.hexdigest()


def stamp(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,allow_nan=False).encode()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,m):
    with p.open("xb") as f:
        f.write(json.dumps(m,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    assert read(p)==m
    return digest(p)


def dump_flat(path,net):
    with path.open("xb") as f:
        for v in net.parameters():
            x=v.detach().cpu().numpy()
            assert x.dtype==np.float32 and np.isfinite(x).all()
            f.write(x.astype("<f4",copy=False).tobytes())
    assert digest(path)==flat(net)
    return digest(path)


def flat(net,omit=None):
    skip=set(map(id,omit.parameters())) if omit is not None else set()
    h=hashlib.sha256()
    for p in net.parameters():
        if id(p)not in skip:
            h.update(p.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
    return h.hexdigest()


def load_flat(path,net,amount,check):
    assert path.stat().st_size==4*amount and digest(path)==check
    x=np.memmap(path,mode="c",dtype="<f4")
    offset=0
    with torch.no_grad():
        for p in net.parameters():
            y=x[offset:offset+p.numel()]
            assert np.isfinite(y).all()
            p.copy_(torch.from_numpy(y).view(p.shape))
            offset+=p.numel()
    assert offset==amount and flat(net)==check
    del x


def select(net):
    return nn.ModuleDict(dict(goal=net.goal,trace=net.trace,tail=net.base.layers[-1]))


def code():
    folder=Path(__file__).resolve().parent
    current={k:digest(folder/(k+".py")) for k in SOURCE}
    current["constants"]=hashlib.sha256(ONLY).hexdigest()
    return current


def prepare(root,device):
    assert sys.flags.isolated and not sys.flags.optimize
    assert device in ("cpu","cuda")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device=="cuda":
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
        assert torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    info=read(root/"manifest.json")
    seed=info["seed"]
    assert 1<=seed<=3 and info["source"]==code() and info["alphabet"]==ALPHABET
    assert info["probes"]==PROBES and info["plan"]==PLAN
    assert set(info["data"])=={"aligned.i16","shuffled.i16","supervision.i16","queries.json"}
    for k,expected in info["data"].items():
        assert digest(root/k)==expected
    return info


def build(root,info,device,fast=False):
    s=info["seed"]
    torch.manual_seed(SEED+s)
    net=Writer(Longview(Refrain("large",fast,1),"fade",fast),"open",fast)
    assert sum(p.numel()for p in net.parameters())==AMOUNT
    assert sum(p.numel()for p in select(net).parameters())==CHANGE
    if info["weights"]=="random":
        assert not (root/"initial.f32").exists()
    else:
        assert info["weights"]==PARENTS[s-1]
        load_flat(root/"initial.f32",net,AMOUNT,info["weights"])
    return net.to(device)


def stream(root,v,device):
    assert v in COURSES
    def load(k):
        arr=np.fromfile(root/(k+".i16"),dtype="<i2").reshape(STEPS,BATCH,TICKS)
        return torch.from_numpy(arr).long().to(device)
    x=load(v)
    target=load("supervision")
    assert (x[:,:,0]==0).all() and (x[:,:,1]==1).all() and (x.min()>=0) and x.max()<4096
    assert ((target==-100)|(target==3)|((target>=8)&(target<4096))).all()
    assert (target!=-100).any(-1).all()
    return x,target


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


def disk(path):
    if shutil.disk_usage(path).free<6*2**30:
        raise RuntimeError("reserve")
