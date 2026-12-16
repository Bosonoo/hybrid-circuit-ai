"""R3SHIFT. Live closed loop. Archive decisions, sensor holds and releases."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shift_world import (N,SALTS,STYLES,LIMIT,scene,switches,selected,ALPHA,ARRIVE,WAIT)
from shift_cell import Moving,Field,LAWS,CODE,TAGS,OUT,HOME,checksum


def load(tag,dev):
    assert tag in TAGS
    net=Field(*tag[:2])
    ckpt=HOME/"R3FLOOD"/(tag+".pt")
    net.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
    data=json.loads((OUT/"R3FLOOD"/(tag+"_fit.json")).read_text())
    assert data["tag"]==tag and data["model"]==checksum(net)
    return net.to(dev).eval().requires_grad_(False)


def cross(model,movie):
    n,h,w,_=movie.a.shape
    count=movie.position.new_zeros(n)
    batch=torch.arange(n,device=count.device)
    live=torch.ones_like(count,dtype=torch.bool)
    first=movie.frame(0,~live)
    state=model.start(first,movie.position)
    events=[]
    for t in range(LIMIT):
        changed=switches(movie.kind,t,count)
        image=movie.frame(t,changed)
        state,act,pulse,wait=model.tick(state,image)
        # Only the apparatus can end an individual session. A collision
        # is a terminal failure. Continue other independent lanes.
        events.append(torch.stack((live,act,pulse,wait,changed),-1))
        count=count+((act<4)&live)
        x,y=state.position.unbind(1)
        xx,yy=x.clamp(0,w-1),y.clamp(0,h-1)
        pixel=torch.where(changed,movie.later[batch,yy,xx],movie.current[batch,yy,xx])
        live=live&act.ne(ARRIVE)&x.eq(xx)&y.eq(yy)&pixel.ne(1)
        if t%16==15 and not live.any():
            break
    assert torch.isfinite(state.voltage).all() and state.voltage.abs().max()<=1.0001
    sessions=[]
    for lane in torch.stack(events,1).tolist():
        active=[item for item in lane if item[0]]
        indices=lambda k:[j for j,e in enumerate(active) if e[k]]
        sessions.append(dict(actions="".join(ALPHA[e[1]] for e in active),
                pulse=indices(2),held=indices(3),change=next(iter(indices(4)),-1)))
    return sessions


@torch.inference_mode()
def run(tag,dev):
    begin=int(time.time())
    cell=load(tag,dev)
    records={}
    for salt in SALTS:
        for style in STYLES:
            deck=scene(salt,style)
            inp=deck.to(dev)
            data={law:cross(Moving(cell,law),inp) for law in LAWS if selected(law,style)}
            records[f"{salt}_{style}"]=dict(film=data,proof=deck.proof())
            print(tag,salt,style,int(time.time())-begin,flush=True)
    doc=dict(tag=tag,model=checksum(cell),started=begin,ended=int(time.time()),trials=records)
    dest=OUT/CODE
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(tag+"_test.json")).write_text(json.dumps(doc,separators=(",",":"))+"\n",
                                         encoding="utf8",newline="\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    arg=cli.parse_args()
    for tag in arg.jobs:
        run(tag,arg.device)
