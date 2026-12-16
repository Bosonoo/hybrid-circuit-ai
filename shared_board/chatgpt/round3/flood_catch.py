"""R3FLOODR. Keep the first decision beyond practice time in each cell."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_test import SWITCH,RESUME,Field,OUT,HOME,checksum,TICKS,TAGS
from flood_world import N,KINDS,INSPECT,layout,ALPHA,WAIT
from flood_cell import CODE as PREVIOUS

CODE="R3FLOODR"
SALTS=(822739,436691)


def policy(index):
    return ["".join(ALPHA[c] for c in row) for row in index.flatten(1).tolist()]


def catch(m,photo,state,k,mode=None):
    x,captured=state
    x=m.step(photo,x,mode)
    current=m.direction(x).argmax(-1)
    if k<=TICKS:
        captured=current
    else:
        captured=torch.where(captured.eq(WAIT),current,captured)
    return (x,captured),current


def start(m,photo):
    return m.initial(photo),torch.full_like(photo[...,0],WAIT,dtype=torch.long)


def trials(model,rgb,style):
    h=start(model,rgb)
    record={}
    for t in range(1,max(INSPECT)+1):
        h,output=catch(model,rgb,h,t)
        if t==SWITCH and style=="fork":
            alternate=tuple(u.roll(N//2,0) for u in h)
        if t in INSPECT:
            record[f"t{t}"]=policy(h[1])
        if t==max(INSPECT):
            original=policy(output)
    if style in ("fork","deep"):
        for mode in ("cut","S" if model.rule=="A" else "A"):
            test=start(model,rgb)
            for i in range(RESUME):
                test,_=catch(model,rgb,test,i+1,mode)
            record[mode]=policy(test[1])
    if style=="fork":
        record["donor"]=policy(alternate[1])
        # The full field changes owners at tick 64. No examiner signal
        # reopens a direction or clears a voltage at the switch.
        for j in range(1,RESUME+1):
            alternate,_=catch(model,rgb,alternate,SWITCH+j)
            if j in (4,16,32,96):
                record[f"change{j}"]=policy(alternate[1])
    assert torch.isfinite(h[0]).all() and h[0].abs().max()<1.0001
    return record,original


@torch.inference_mode()
def examine(tag,dev):
    model=Field(*tag[:2])
    before=json.loads((OUT/PREVIOUS/(tag+"_fit.json")).read_text())
    model.load_state_dict(torch.load(HOME/PREVIOUS/(tag+".pt"),map_location="cpu",weights_only=True))
    assert before["model"]==checksum(model) and tag==before["tag"]
    model=model.to(dev).requires_grad_(False).eval()
    panels={}
    start_time=int(time.time())
    for salt in SALTS:
        for kind in KINDS:
            deck=layout(salt,kind)
            values,old=trials(model,deck.photo.to(dev),kind)
            panels[f"{salt}_{kind}"]=dict(proof=deck.proof(),policy=values,original=old)
        print(tag,salt,len(panels),int(time.time())-start_time,flush=True)
    info=dict(tag=tag,model=checksum(model),trials=panels,ticks=TICKS,
              started=start_time,ended=int(time.time()))
    folder=OUT/CODE
    folder.mkdir(exist_ok=True,parents=True)
    (folder/(tag+"_test.json")).write_text(json.dumps(info,separators=(",",":"))+"\n",
                                            encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    opt=cli.parse_args()
    torch.set_num_threads(1)
    for item in opt.jobs:
        examine(item,opt.device)
