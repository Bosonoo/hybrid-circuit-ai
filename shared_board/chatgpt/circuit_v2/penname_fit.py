"""Fit shared phasic currents to isolated trajectories. No word examples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from penname_cases import ALPHABET,TICKS,SHIFT,lock,demo
from penname_cell import STEPS,BASE,RIDGE,COUNT,DIM,SIZE,coil,wave


LOCK="d7782a80ddf78ed6eeb8d6cd126ca1916981505c18783f6577c31d56e443cf93"


def receipt(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,row):
    data=json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.is_file():
        assert path.read_bytes()==data
    else:
        tmp=path.with_suffix(".partial")
        with tmp.open("xb") as f:
            f.write(data)
        tmp.rename(path)


def source(*modules):
    return {k:receipt(Path(__file__).with_name(k+".py")) for k in modules}


def fit(seed):
    assert TICKS==STEPS and len(ALPHABET)==COUNT and SHIFT==BASE
    assert lock()==LOCK
    bases=coil(seed)
    assert np.allclose(bases.T @ bases,np.eye(COUNT))
    design=wave(np.arange(STEPS))
    target=[]
    for c in ALPHABET:
        xy,pressure=demo(c)
        target.append(np.column_stack([xy[:-1],np.diff(xy,axis=0),pressure]))
    responses=np.stack(target)
    # Solve ridge on the tensor product. The glyph basis is orthogonal.
    left=np.linalg.solve(design.T @ design+RIDGE*np.eye(DIM),design.T)
    solution=bases.T @ (left @ responses).reshape(COUNT,-1)
    x=np.random.default_rng(seed+41933).normal(size=(COUNT*STEPS,2))*2.5
    y=.85*x
    reg=np.linalg.solve(x.T @ x+RIDGE*np.eye(2),x.T @ y)
    weights=np.concatenate((solution.ravel(),reg.ravel())).astype("<f4")
    assert weights.shape==(SIZE,) and np.isfinite(weights).all()
    pred=design @ (bases @ weights[:-4].reshape(COUNT,-1)).reshape(COUNT,DIM,5)
    mse=((pred-responses)**2).mean((0,1))
    return weights,dict(seed=seed,seal=LOCK,steps=STEPS,ridge=RIDGE,coils=COUNT,harmonic=DIM,
            params=SIZE,training=COUNT*STEPS,targets=sha256(responses.tobytes()).hexdigest(),
            error=mse.tolist(),gain=reg.tolist(),sha=sha256(weights.tobytes()).hexdigest(),
            code=source("penname_fit","penname_cell","penname_cases"))


def load(root,seed):
    path=root/("v2pennamefit"+str(seed))
    signed=json.loads((path/"fit.json").read_bytes())
    w=path/"head.f32"
    assert signed["sha"]==receipt(w) and signed["seed"]==seed and signed["seal"]==LOCK
    assert signed["code"]==source("penname_fit","penname_cell","penname_cases")
    return np.fromfile(w,"<f4"),signed


def train(root,seed):
    folder=root/("v2pennamefit"+str(seed))
    folder.mkdir(exist_ok=True)
    file=folder/"head.f32"
    if (folder/"fit.json").exists():
        return load(root,seed)[1]
    start=time.monotonic()
    w,data=fit(seed)
    again,proof=fit(seed)
    assert proof==data and np.array_equal(again,w)
    if not file.exists():
        with file.open("xb") as f:
            f.write(w.tobytes())
    assert receipt(file)==data["sha"]
    save(folder/"fit.json",dict(**data,seconds=time.monotonic()-start,repeated=1))
    return load(root,seed)[1]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    for i in range(1,4):
        meta=train(a.root,i)
        print(i,meta["params"],meta["sha"],meta["error"],flush=True)
