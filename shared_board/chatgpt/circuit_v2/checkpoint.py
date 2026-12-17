"""Deterministic setup and strictly local checkpoints. No device activation."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

import contract as io
from companion import State, Circuit
from core import Charge
from clocked import Shared, Sample
from sensor import Vision
from world import TeacherState, Scenes
from runtime import Context, tensors
import release

RECORDS = [Shared, Sample, State, Charge, Vision, io.Body, TeacherState, Scenes, Context]


def initialise(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(49100+seed)
    torch.manual_seed(49100+seed)
    np.random.seed(49100+seed)


def source():
    return {x.name:release.digest(x.read_bytes().replace(b"\r\n",b"\n"))
            for x in sorted(release.HERE.glob("*.py"))}


def private(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,70}",name):
        raise ValueError("One local run name required")
    path=release.HOME/name
    if path.is_symlink() or path.resolve().parent!=release.HOME:
        raise ValueError("Untrusted destination")
    return path


def locate(item):
    path=Path(item)
    path=(release.HOME/path).resolve()
    if path.parent.parent!=release.HOME or path.suffix!=".pt":
        raise ValueError("Checkpoints must be in a private run directory")
    return path


def reference(path):
    return str(path.relative_to(release.HOME).as_posix())


def rng(device):
    gen, state, pos, has_gauss, value = np.random.get_state()
    return {"torch":torch.get_rng_state(),"python":random.getstate(),
            "numpy":(gen,state.tolist(),pos,has_gauss,value),
            "cuda":torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None}


def restore(r,device):
    torch.set_rng_state(r["torch"].cpu())
    random.setstate(r["python"])
    gen,state,pos,g,x=r["numpy"]
    np.random.set_state((gen,np.asarray(state,dtype=np.uint32),pos,g,x))
    if r["cuda"] is not None:
        torch.cuda.set_rng_state(r["cuda"].cpu(),device)


def read(item,device="cpu"):
    path=locate(item)
    if path.with_suffix(".sha256").read_text().strip()!=release.digest(path.read_bytes()):
        raise ValueError("Invalid checkpoint digest")
    with torch.serialization.safe_globals(RECORDS):
        d=torch.load(path,map_location=device,weights_only=True)
    cfg=io.Config(**d["config"])
    release.inv(cfg.stamp()==d["stamp"] and d["release"]==release.MANIFEST,
                "Inconsistent configuration or base release")
    return d


def position(cfg,done):
    # Per-lane simulated ticks in this phase. The state also stores the
    # time within the current world. A cached loss performs no new tick.
    if cfg.stage=="move":
        return 0
    if cfg.stage.startswith("rehearse_"):
        if done%250:
            raise ValueError("Rehearsal checkpoints require a table refresh boundary")
        return done//250*8*cfg.ticks
    return done*cfg.ticks


def save(folder,model,optim,sched,ctx,scene,cfg,done,source_hash,traces):
    stop=folder/f"u{done:06}.pt"
    tmp=stop.with_suffix(".part")
    if stop.exists() or stop.with_suffix(".sha256").exists():
        raise FileExistsError(stop.name)
    obj=dict(stamp=cfg.stamp(),config=dataclasses.asdict(cfg),step=done,
             model=model.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),
             ctx=ctx,scene=scene,stream_position=position(cfg,done),position_schema=2,random=rng(cfg.device),
             release=release.MANIFEST,sources=source_hash,traces=traces)
    with tmp.open("xb") as fh:
        torch.save(obj,fh)
        fh.flush()
        os.fsync(fh.fileno())
    digest=release.digest(tmp.read_bytes())
    tmp.rename(stop)
    with stop.with_suffix(".sha256").open("x") as f:
        f.write(digest+"\n")
    return stop


def differences(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((differences(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(tuple,list)):
        return max((differences(x,y) for x,y in zip(a,b,strict=True)),default=0.)
    if torch.is_tensor(a):
        assert a.shape==b.shape and a.dtype==b.dtype
        if torch.equal(a,b):
            return 0.
        if a.is_floating_point():
            return float((a-b).abs().max())
        raise ValueError("Discrete replay mismatch")
    assert a==b
    return 0.


def compare(generated,expected):
    a,b=read(generated),read(expected)
    assert a["stamp"]==b["stamp"] and a["step"]==b["step"]==110
    assert list(a["traces"])==list(b["traces"])==list(range(101,111))
    gaps={k:differences(a[k],b[k]) for k in
          ("model","ctx","optimizer","scheduler","scene","random","traces")}
    exact=all(torch.equal(a["traces"][i][key],b["traces"][i][key])
              for i in a["traces"] for key in ("decisions","applied","buttons","keys"))
    return dict(gaps=gaps,events_exact=exact,updates=10,
                passed=exact and all(x<=1.e-6 for x in gaps.values()))


def record(path,values):
    with path.open("x",encoding="utf-8") as f:
        json.dump(values,f,indent=2,allow_nan=False)
        f.write("\n")


def log(path,values):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(values,separators=(",",":"),allow_nan=False)+"\n")
