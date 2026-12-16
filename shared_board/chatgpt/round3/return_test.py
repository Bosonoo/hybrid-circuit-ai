"""R3FIELDR. Replay frozen short-walk policies with and without propagation."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from field_cell import Field,TAGS,CODE as PARENT
from field_world import make,codes,SIDE,TOUCH,DONE,LIFT,LIMIT,PANELS
from field_fit import HOME,OUT,save,modelsum
from return_field import Branch,spread,SETTLE,RHO

CODE="R3FIELDR"
SALTS=(656357,894067)


def load(tag,dev,kind=Branch,root=HOME):
    model=kind(tag[0])
    path=root/PARENT/(tag+".pt")
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    spec=json.loads((OUT/PARENT/(tag+"_fit.json")).read_text())
    assert modelsum(model)==spec["model"]
    return model.to(dev).eval().requires_grad_(False)


def arms(kind):
    mods=["normal"]
    if kind!="empty":
        mods.append("flat")
    if kind=="detail":
        mods+=["old","local","brief"]
    if kind=="mixed":
        mods+=["exchange","erase","pool"]
    if kind=="box":
        mods+=["gap"]
    if kind=="blur":
        mods+=["soft"]
    return mods


def key(salt,kind,mode):
    return str(salt)+"_"+kind+("" if mode=="normal" else "_"+mode)


def film(model,frame,dev,mode):
    n=len(frame.pen)
    args=frame.sensor.to(dev),frame.pen.to(dev)
    state=model.activate(*args) if mode=="old" else model.activate(*args,mode)
    if mode=="exchange":
        assert torch.equal(frame.pen,frame.pen.roll(n//2,0))
        state=state._replace(presence=state.presence.roll(n//2,0),start=state.start.roll(n//2,0))
    out=[]
    for j in range(LIMIT):
        action,state=model.step(state,mode)
        out.append(action)
        if j%16==15 and not state.running.any():
            break
    values=F.pad(torch.stack(out,1),(0,LIMIT-len(out)),value=DONE)
    return codes(values.cpu())


@torch.inference_mode()
def examine(tag,dev,root):
    before=int(time.time())
    model=load(tag,dev,root=root)
    old=load(tag,dev,Field,root)
    assert modelsum(model)==modelsum(old)
    data={}
    for salt in SALTS:
        for kind in PANELS:
            picture=make(salt,kind)
            for mode in arms(kind):
                result=film(old if mode=="old" else model,picture,dev,mode)
                data[key(salt,kind,mode)]=dict(proof=picture.evidence(),actions=result)
            print(tag,salt,kind,len(data),int(time.time())-before,flush=True)
    save(OUT/CODE/(tag+"_test.json"),dict(tag=tag,checksum=modelsum(model),
         panels=data,started=before,ended=int(time.time()),steps=SETTLE,retention=RHO))


def selftest():
    seed=torch.zeros(2,SIDE,SIDE)
    seed[:,3,3]=1.
    wet=torch.zeros_like(seed)
    wet[:,3,4:20]=1.
    wet[1,3,10]=0.
    for k in (0,4,SETTLE):
        v=spread(seed.flatten(1),wet.flatten(1),k).reshape_as(wet)
        far=torch.tensor([min(16,k),min(6,k)])
        assert torch.equal(v.ne(0).sum((1,2)),far+1)
        assert torch.allclose(v[torch.arange(2),3,3+far],RHO**far.float(),atol=1.e-6)
    assert 0<.005<.01<RHO**SETTLE
    print("short circuit, attenuation and broken path verified")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--root",type=Path,default=HOME)
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    args=cli.parse_args()
    torch.set_num_threads(1)
    selftest()
    for job in args.jobs:
        examine(job,args.device,args.root)
