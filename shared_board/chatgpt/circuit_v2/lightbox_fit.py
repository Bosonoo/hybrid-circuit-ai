"""Fit the two receptive wirings without any access to the new style pair."""
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import argparse
import json
import math
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from keyway_world import atlas
from book_train import count,assign,weights,store,setup,signature,digest
from lightbox_cell import SEED,WIRES,Light
from frieze_fit import receipt,mark

BASE="080bcd1113b65c31e08fb5e433d3cad4c7f5dbf2f68e5c495033be31f6ce7106"
WIDE="25b0d565a5c11dbe204679f72a1dae22165e4a2eb658cb4219d7293162b51d4d"
STEPS=1600
BATCH=128
MAX_RATE=.003
WARM=100


def inputs(root):
    x,b=atlas(root)
    t=np.load(root/"practice_type.npy",allow_pickle=False)
    proof=json.loads((root/"practice_type.json").read_bytes())
    assert t.shape==(72,95,16,8) and b==BASE
    assert WIDE==proof["digest"]==mark(t.tobytes())
    assert all(z["name"].lower() not in ("cour","courbd","lucon","consola","consolab") for z in proof["faces"])
    return torch.from_numpy(np.concatenate([x[:2],t])).float()/255.


def batch(bank,gen):
    # Contrast, subpixel shifts and blur vary independently of symbol identity.
    n=BATCH
    def uniform(*shape):
        return torch.rand(*shape,generator=gen)
    turn=torch.randint(95,(n,),generator=gen)
    pair=torch.randint(2,(n,),generator=gen)
    extra=torch.randint(2,74,(n,),generator=gen)
    group=torch.where(uniform(n)<.2,pair,extra)
    x=bank[group,turn][:,None]
    gain=.7+.7*uniform(n,1,1,1)
    blur=.4*uniform(n,1,1,1)
    a=torch.eye(2,3).expand(n,-1,-1).clone()
    a[:,:,2]=(2*uniform(n,2)-1)*torch.tensor([.80/4,1.10/8])
    shifted=F.grid_sample(x,F.affine_grid(a,x.shape,align_corners=False),align_corners=False)
    y=shifted.lerp(F.avg_pool2d(shifted,3,1,1),blur)
    x=torch.where(uniform(n,1,1,1)<.55,(gain*y).clamp(0.,1.),x)
    return F.normalize(x.flatten(1),dim=1),turn


def new(i,wire):
    setup("cpu",SEED+i)
    model=Light(i,wire)
    return model,torch.optim.AdamW(model.parameters(),lr=MAX_RATE,weight_decay=.01)


def config(i,wire):
    model,_=new(i,wire)
    return dict(seed=i,wire=wire,salt=SEED+i,count=count(model),permutation=mark(model.order.numpy().tobytes()),
                practice=BASE,first=2,additional=WIDE,source=SEED+500+i,
                batch=BATCH,steps=STEPS,peak=MAX_RATE,warm=WARM,clip=1.,minimum=.05,weight_decay=.01,
                setup="AdamW",cpu=1,programs={n:receipt(n) for n in
                   ("lightbox_cell","lightbox_fit","training_fonts","letterpress","keyway_world")})


def directory(root,i):
    return root/("v2lightboxfit"+str(i))


def rate(k):
    return MAX_RATE*(k/WARM if k<=WARM else .05+.475*(1.+math.cos(math.pi*(k-WARM)/(STEPS-WARM))))


def train(bank,i,wire,folder,cfg):
    t=time.monotonic()
    gen=torch.Generator().manual_seed(cfg["source"])
    net,optim=new(i,wire)
    seen=sha256()
    def update(k,record):
        x,y=batch(bank,gen)
        if record:
            seen.update(x.numpy().tobytes())
            seen.update(y.numpy().tobytes())
        lr=rate(k)
        for a in optim.param_groups:
            a["lr"]=lr
        optim.zero_grad(set_to_none=True)
        scores=net(x)
        loss=F.cross_entropy(scores,y)
        loss.backward()
        size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        return dict(step=k,lr=lr,loss=float(loss.detach()),norm=float(size),
                    correct=int((scores.argmax(1)==y).sum()))
    log=[update(j,True) for j in range(1,101)]
    state=deepcopy((net.state_dict(),optim.state_dict(),gen.get_state()))
    extra=[update(j,False) for j in range(101,111)]
    live=deepcopy(net.state_dict())
    net,optim=new(i,wire)
    net.load_state_dict(state[0])
    optim.load_state_dict(state[1])
    gen.set_state(state[2])
    log.extend(update(j,True) for j in range(101,111))
    assert extra==log[100:] and all(torch.equal(q,live[k]) for k,q in net.state_dict().items())
    log.extend(update(j,True) for j in range(111,STEPS+1))
    path=folder/(wire+".f32")
    if not path.exists():
        weights(path,net)
    other,_=new(i,wire)
    assign(path,other)
    assert all(torch.equal(a,b) for a,b in zip(net.parameters(),other.parameters(),strict=True))
    return dict(config=signature(cfg),sha=digest(path),through=STEPS,repeated=10,
        practice=seen.hexdigest(),updates=log,seconds=time.monotonic()-t)


def fit(root,i):
    folder=directory(root,i)
    folder.mkdir(exist_ok=True)
    bank=inputs(root)
    want={w:config(i,w) for w in WIRES}
    p=folder/"settings.json"
    if not p.exists():
        store(p,want)
    assert json.loads(p.read_bytes())==want
    before=None
    for wire in WIRES:
        end=folder/(wire+".json")
        if not end.exists():
            store(end,train(bank,i,wire,folder,want[wire]))
        z=json.loads(end.read_bytes())
        assert z["config"]==signature(want[wire]) and z["sha"]==digest(folder/(wire+".f32"))
        assert before is None or before==z["practice"]
        before=z["practice"]
        print(i,wire,want[wire]["count"],z["updates"][-1],round(z["seconds"],1),flush=True)


def restored(root,i):
    folder=directory(root,i)
    want={w:config(i,w) for w in WIRES}
    assert json.loads((folder/"settings.json").read_bytes())==want
    proof={}
    weights_by_wire={}
    seen=set()
    for wire in WIRES:
        net,_=new(i,wire)
        record=json.loads((folder/(wire+".json")).read_bytes())
        assert record["config"]==signature(want[wire]) and record["repeated"]==10
        path=folder/(wire+".f32")
        assert digest(path)==record["sha"]
        assign(path,net)
        proof[wire]=record["sha"]
        weights_by_wire[wire]=net.eval().requires_grad_(False)
        seen.add(record["practice"])
    assert len(seen)==1
    return weights_by_wire,proof


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("i",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
