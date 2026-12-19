"""Generate independent images and train the presence contact locally."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import random

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lasttap_cell import light
from parcel_world import PRACTICE,mark
from visitkeys import reference,FIXTURE


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def render(f,root):
    r=random.Random(490765)
    images=[]
    present=[]
    for i in range(1024):
        names=r.sample(PRACTICE,3)
        screen=f.Desk(seed=1907311+i,ask=("giver","receiver","other")[i%3],response="point")
        screen.x,screen.y=r.uniform(1,798),r.uniform(1,448)
        screen.tiles=dict(zip(names,screen.tiles.values()))
        screen.page="answer" if i%4<2 else "done"
        screen.submitted=names[0] if i%4==2 else None
        if i%4==1:
            screen.pressed=r.choice(names)
            x,y=f.center(screen.tiles[screen.pressed])
            screen.x=x+r.uniform(-65,65)
            screen.y=y+r.uniform(-14,14)
            screen.down=True
        image=np.array(screen.frame())
        if i%4==3:
            image.fill(r.randint(0,255))
        images.append(light(image))
        present.append(int(i%4<2))
    x=np.stack(images)
    y=np.array(present,dtype=np.float32)
    folder=root/"v2lastlensschool"
    folder.mkdir()
    with (folder/"light.npz").open("xb") as out:
        np.savez_compressed(out,x=x,y=y)
    with (folder/"receipt.json").open("x") as out:
        json.dump(dict(n=len(x),fixture=FIXTURE,yes=int(y.sum()),inputs=mark(x),targets=mark(y),
                    archive=digest(folder/"light.npz"),generator=490765),out)
    print(x.shape,mark(x),flush=True)


def train(root,seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.manual_seed(605230+seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    study=root/"v2lastlensschool"
    r=json.loads((study/"receipt.json").read_bytes())
    assert r["fixture"]==FIXTURE and digest(study/"light.npz")==r["archive"]
    with np.load(study/"light.npz",allow_pickle=False) as pack:
        x,y=torch.from_numpy(pack["x"]),torch.from_numpy(pack["y"])
    assert mark(x.numpy())==r["inputs"] and mark(y.numpy())==r["targets"]
    assert len(x)==len(y)==1024 and y.sum()==512
    fit=nn.Linear(1000,1)
    opt=torch.optim.Adam(fit.parameters(),lr=.003)
    rows=[]
    for j in range(1,401):
        idx=torch.randint(1024,(64,))
        value=fit(x[idx]).flatten()
        loss=F.binary_cross_entropy_with_logits(value,y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(fit.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if j==1 or j%50==0:
            with torch.no_grad():
                out=fit(x).flatten()
                rows.append(dict(step=j,gradient=float(grad),loss=loss.item(),
                             hits=int(((out>=0)==y.bool()).sum()),min_open=float(out[y==1].min()),
                             max_closed=float(out[y==0].max())))
    a=torch.cat([p.detach().flatten() for p in fit.parameters()]).numpy()
    via=x.numpy() @ a[:-1]+a[-1]
    assert np.array_equal(via>=0,out.numpy()>=0)
    folder=root/("v2lastlens"+str(seed))
    folder.mkdir()
    with (folder/"read.npy").open("xb") as out:
        np.save(out,a)
    with (folder/"fit.json").open("x") as out:
        json.dump(dict(seed=seed,rate=.003,batch=64,clip=1.,steps=400,inputs=r["inputs"],params=len(a),
                    weights=digest(folder/"read.npy"),source=digest(Path(__file__)),
                    cell=digest(Path(__file__).with_name("lasttap_cell.py")),rows=rows,
                    elapsed=time.perf_counter()-start),out,allow_nan=False)
    print(seed,rows[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--fixture",type=Path)
    q=p.parse_args()
    if q.fixture:
        render(reference(q.fixture),q.root)
    else:
        for j in (1,2,3):
            train(q.root,j)
