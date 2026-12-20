"""Three signed ridge fits of the isolated motor contact. No example file needed."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from frieze_cell import SIZE,code,CYCLE,phase,COUNT,SLOTS,Hand
from frieze_deck import freeze,STEPS,SHAPES,anchor,teaching

RIDGE=.0001
LOCK="2a8859b61f485dc3f79cc5fbeeef0119049d71374790e94aa5b11449acd5f669"


def mark(b):
    return sha256(b).hexdigest()


def receipt(name):
    return mark(Path(__file__).with_name(name+".py").read_bytes())


def write(path,data):
    raw=json.dumps(data,allow_nan=False,sort_keys=True,indent=1).encode("ascii")
    if path.exists():
        assert path.read_bytes()==raw
    else:
        with path.open("xb") as f:
            f.write(raw)


def ridge(x,y):
    return np.linalg.solve(x.T @ x+RIDGE*np.eye(x.shape[1]),x.T @ y)


def fit(seed):
    assert CYCLE==STEPS and len(SHAPES)==COUNT and freeze()==LOCK
    xy=np.random.default_rng(94105+seed).normal(size=(8192,2))*2.5
    tracking=ridge(xy,.85*xy)
    platform=code(seed,SLOTS)
    dest=np.stack([anchor(k) for k in range(SLOTS)])
    centre=ridge(platform,dest)
    b=code(seed,COUNT)
    x=phase()
    y=np.stack([teaching(j) for j in range(COUNT)])
    # Orthogonal change of stimulus basis. Solve jointly for the twelve charges.
    mapping=b.T @ (np.linalg.solve(x.T @ x+RIDGE*np.eye(x.shape[1]),x.T) @ y).reshape(COUNT,-1)
    value=np.concatenate([mapping.ravel(),centre.ravel(),tracking.ravel()]).astype("<f4")
    assert value.size==SIZE and np.isfinite(value).all()
    estimate=x @ (b @ mapping).reshape(COUNT,x.shape[1],5)
    meta=dict(seed=seed,examples=y.shape[0]*y.shape[1],duration=CYCLE,study=LOCK,
       params=SIZE,ridge=RIDGE,feedback=tracking.tolist(),transfers=len(xy),locations=SLOTS,
       stimuli=mark(y.astype("<f8").tobytes()),error=((y-estimate)**2).mean(axis=(0,1)).tolist(),
       centre_max=float(abs(platform @ centre-dest).max()),sha=mark(value.tobytes()),
       source={f:receipt(f) for f in ("frieze_fit","frieze_cell","frieze_art","frieze_deck")})
    return value,meta


def load(root,seed):
    p=root/("v2friezefit"+str(seed))
    cfg=json.loads((p/"fit.json").read_bytes())
    raw=(p/"head.f32").read_bytes()
    assert cfg["study"]==LOCK and cfg["seed"]==seed and cfg["sha"]==mark(raw)
    assert cfg["source"]=={k:receipt(k) for k in cfg["source"]}
    return np.frombuffer(raw,"<f4"),cfg


def train(root,seed):
    p=root/("v2friezefit"+str(seed))
    p.mkdir(exist_ok=True)
    value,doc=fit(seed)
    path=p/"head.f32"
    if not path.exists():
        with path.open("xb") as f:
            f.write(value.tobytes())
    assert path.read_bytes()==value.tobytes()
    write(p/"fit.json",doc)
    w,info=load(root,seed)
    assert np.array_equal(w,value) and doc==info
    print(seed,doc["params"],doc["sha"],doc["error"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    for i in (1,2,3):
        train(root,i)
