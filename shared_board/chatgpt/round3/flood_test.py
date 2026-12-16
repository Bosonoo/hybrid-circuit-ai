"""R3FLOOD. After k updates the frozen bid field can direct the cursor."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_fit import Field,CODE,TAGS,HOME,OUT,course,fit,check,checksum,TICKS
from flood_world import N,KINDS,SALTS,INSPECT,ALPHA,layout

SWITCH=64
RESUME=96


def policy(model,state):
    assert torch.isfinite(state).all() and state.abs().max()<1.0001
    q=model.direction(state).argmax(-1)
    return ["".join(ALPHA[x] for x in row) for row in q.flatten(1).tolist()]


def trials(model,rgb,style):
    h=model.initial(rgb)
    record={}
    for t in range(1,max(INSPECT)+1):
        h=model.step(rgb,h)
        if t in INSPECT:
            record[f"t{t}"]=policy(model,h)
    if style in ("fork","deep"):
        for mode in ("cut","S" if model.rule=="A" else "A"):
            test=model.initial(rgb)
            for i in range(RESUME):
                test=model.step(rgb,test,mode)
            record[mode]=policy(model,test)
    if style=="fork":
        # Full hidden-field exchange at a late time. The counterpart has the other
        # gate open. No swapped image or external assistance after exchange.
        h2=model.initial(rgb)
        for t in range(SWITCH):
            h2=model.step(rgb,h2)
        record["donor"]=policy(model,h2.roll(N//2,0))
        # Suddenly close one gate and open the other. This is equivalent
        # to injecting the matching prior state from the other history.
        h2=h2.roll(N//2,0)
        for j in range(1,RESUME+1):
            h2=model.step(rgb,h2)
            if j in (4,16,32,96):
                record[f"change{j}"]=policy(model,h2)
    return record


@torch.inference_mode()
def examine(tag,model,dev):
    panels={}
    start=int(time.time())
    for salt in SALTS:
        for kind in KINDS:
            deck=layout(salt,kind)
            values=trials(model,deck.photo.to(dev),kind)
            panels[f"{salt}_{kind}"]=dict(proof=deck.proof(),policy=values)
        print(tag,salt,len(panels),int(time.time())-start,flush=True)
    info=dict(tag=tag,model=checksum(model),trials=panels,started=start,ended=int(time.time()))
    (OUT/CODE/(tag+"_test.json")).write_text(json.dumps(info,separators=(",",":"))+"\n",
                                              encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    opt=cli.parse_args()
    torch.set_num_threads(1)
    check(opt.device)
    cache={}
    for tag in opt.jobs:
        seed=int(tag[-1])
        if seed not in cache:
            cache[seed]=course(seed,opt.device)
        model=fit(tag,opt.device,cache[seed])
        examine(tag,model,opt.device)
