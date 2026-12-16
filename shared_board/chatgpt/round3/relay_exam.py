"""R3DCR. No optimizer or action memory. Keep the last weights in every arm."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_exam import (capture,OUT,TAGS,CODE as PARENT,checksum,save)
from steady_fit import HOME
from relay_world import (SALTS,STATIC,ARCHIVE,HOLD,TIMES,collection,track)
from relay_cell import Relay,VARIANTS,CODE


def load(tag,dev):
    model=Relay(*tag[:2])
    model.load_state_dict(torch.load(HOME/PARENT/(tag+".pt"),map_location="cpu",weights_only=True))
    doc=json.loads((OUT/PARENT/(tag+"_fit.json")).read_text())
    assert doc["tag"]==tag and doc["model"]==checksum(model)
    return model.to(dev).eval().requires_grad_(False)


@torch.inference_mode()
def run(tag,decks,dev):
    begin=int(time.time())
    trials={}
    model=load(tag,dev)
    for salt,worlds in decks.items():
        for k in (*STATIC,*ARCHIVE,"track"):
            w=worlds[k]
            rgb=w.photo.to(dev)
            if k not in ("lost","dark"):
                old=model.initial(rgb)
            times=HOLD if k in STATIC else ((256,) if k=="track" else TIMES)
            old,log=capture(model,rgb,old,times=times)
            if k=="duel":
                for op in ("cut","A" if tag[1]=="S" else "S"):
                    _,ctrl=capture(model,rgb,model.initial(rgb),op,(256,))
                    log[op]=ctrl["t256"]
            extra={}
            if k in ("duel","far"):
                for name in VARIANTS:
                    model.variant=name
                    _,ctrl=capture(model,rgb,model.initial(rgb),times=(256,))
                    extra[name]=ctrl["t256"]
                model.variant="both"
            trials[f"{salt}_{k}"]=dict(proof=w.proof(),policy=log,extras=extra)
        print(tag,salt,int(time.time())-begin,flush=True)
    root=OUT/CODE
    root.mkdir(exist_ok=True,parents=True)
    save(root/(tag+"_test.json"),dict(tag=tag,model=checksum(model),trials=trials,
                            threshold=float(model.threshold.exp()),started=begin,ended=int(time.time())))


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    cli.add_argument("--device",default="cuda")
    opt=cli.parse_args()
    cache={s:{**collection(s),"track":track(s)} for s in SALTS}
    for tag in opt.jobs:
        run(tag,cache,opt.device)
