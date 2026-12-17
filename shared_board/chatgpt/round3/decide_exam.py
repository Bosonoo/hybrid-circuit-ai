"""R3PONDERR. Record every physical read and first-action candidate for replay."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from decide_fit import (core,CODE,checksum,traces,OUT,ARMS,TICKS,EVENTS,
                        BODIES,load,store,trained)
from ponder_world import DECKS,make,TEST
from decide_cell import SALTS,future

ABC="0123456789abcdefghijklmnopqrstuvwxyz"
SCALE=100000


def pack(z):
    return "".join(ABC[x] for x in z.flatten().tolist())


def fixed(z):
    assert torch.isfinite(z).all()
    return (z*SCALE).round().int().tolist()


def votes(net,x,latent):
    step,p,anticipate=net(x)
    labels=step.argmax(-1)
    # Compare predictions against actual future voltages, then shift by a
    # whole history. Exclude the last moment as no future is left there.
    pred=anticipate[:,:,:-1]
    stamp=latent[:,:,:-1]
    sim=(pred*stamp).sum(-1).mean((-2,-1))
    wrong=(pred*stamp.roll(1,0)).sum(-1).mean((-2,-1))
    return dict(action=pack(labels),begin=fixed(p[:,:,0].softmax(-1)),
                probability=fixed(p[:,:,-1].softmax(-1)),effect=fixed(sim),
                unrelated=fixed(wrong),peak=fixed(p[:,:,-1].softmax(-1).amax(-1)))


@torch.inference_mode()
def exam(body):
    start=int(time.time())
    net=core(body,"all")
    before=checksum(net)
    brains={}
    ids={}
    for arm in ARMS:
        tag=body[0]+arm+body[-1]
        brains[arm]=trained(tag)
        ids[arm]=checksum(brains[arm])
        assert load(OUT/CODE/(tag+"_fit.json"))["practice"]["body"]==before
    panels=[]
    for seed in SALTS:
        for kind in DECKS:
            w=make(seed,kind)
            pieces=[traces(net,w.take(i,i+64)) for i in range(0,TEST,64)]
            x,reported=(torch.cat([q[j] for q in pieces]) for j in (0,1))
            state=[z[2] for z in pieces]
            assert x.shape[:3]==(TEST,len(EVENTS),TICKS)
            latent=future(x)
            traces_by_arm={a:votes(model,x,latent) for a,model in brains.items()}
            panels.append(dict(salt=seed,kind=kind,proof=w.proof(),snapshot=state,
                        report=pack(reported),responses=traces_by_arm))
            print(body,seed,kind,flush=True)
    assert checksum(net)==before and ids=={k:checksum(v) for k,v in brains.items()}
    store(OUT/CODE/(body+"_test.json"),dict(tag=body,body=before,models=ids,
          started=start,ended=int(time.time()),panels=panels))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=BODIES,default=BODIES)
    for body in p.parse_args().jobs:
        exam(body)
