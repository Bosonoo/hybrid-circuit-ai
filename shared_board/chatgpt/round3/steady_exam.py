"""R3DC. Do not turn off any current between changes of the picture."""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_world import (SALTS,N,ARCHIVE,STATIC,ALPHA,HOLD,TIMES,collection)
from steady_fit import (OUT,CODE,TAGS,check,course,fit,checksum,save)


def capture(model,rgb,voltage,mode=None,times=TIMES):
    optical=model.opto(rgb)
    log={}
    for tick in range(1,max(times)+1):
        new=model.step(optical,voltage,mode)
        if tick in times:
            assert torch.isfinite(new).all() and new.min()>=0 and new.max()<=1
            q=model.direction(optical,new).argmax(-1)
            codes=["".join(ALPHA[i] for i in row) for row in q.flatten(1).tolist()]
            log["t"+str(tick)]=dict(actions=codes,
                    change=float((new-voltage).abs().max()),peak=float(new.max()))
        voltage=new
    return voltage,log


@torch.inference_mode()
def run(tag,model,decks,dev):
    begin=int(time.time())
    trials={}
    for s,worlds in decks.items():
        for k in (*STATIC,*ARCHIVE):
            w=worlds[k]
            rgb=w.photo.to(dev)
            if k in STATIC or k=="duel":
                old=model.initial(rgb)
            # Otherwise use the exact old voltage with no reset or pulse.
            old,log=capture(model,rgb,old,times=HOLD if k in STATIC else TIMES)
            if k=="duel":
                for op in ("cut","A" if tag[1]=="S" else "S"):
                    _,control=capture(model,rgb,model.initial(rgb),op,(256,))
                    log[op]=control["t256"]
            trials[f"{s}_{k}"]=dict(proof=w.proof(),policy=log)
        print(tag,s,int(time.time())-begin,flush=True)
    save(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=checksum(model),trials=trials,
         started=begin,ended=int(time.time())))


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    a=cli.parse_args()
    check(a.device)
    cache={}
    decks={s:collection(s) for s in SALTS}
    for tag in a.jobs:
        seed=int(tag[-1])
        if seed not in cache:
            cache[seed]=course(seed,a.device)
        model=fit(tag,a.device,cache[seed])
        run(tag,model,decks,a.device)
