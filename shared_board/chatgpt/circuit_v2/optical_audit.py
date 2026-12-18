"""Counterfactual replay on retained DESK traces. No fit and no live controller.

This uses the grader's chosen colour, positions and the rounded cursor
log, so it is a diagnostic. Never import this from the transition.
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from desk import rough,responsive
from ink_board import draw
import mini_windows as ui
from trainer import now


def readings(net,x):
    return responsive(net.surroundings(rough(x)))


def reconstruct(net,screen,r):
    t=r["transitions"][-1]
    time=torch.arange(t,len(r["cursor"]))
    left=torch.zeros_like(time,dtype=torch.bool)
    pic=r["picture"]
    for j,edge in enumerate(pic["down"]):
        end=pic["up"][j] if j<len(pic["up"]) else time[-1]+1
        left|=(time>=edge)&(time<end)
    held=torch.cat((left[:1]&False,left[:-1]))
    pos=torch.tensor(r["cursor"])[t-1:]
    p=torch.where(held[:,None],pos[:-1],pos[1:])
    empty=torch.zeros(len(time),128,128,dtype=torch.bool)
    ink=draw(empty,p,pos[1:],left)
    surface=ink.byte().cummax(0).values.bool()
    # Original scorer counts separately per stroke. Keep overlaps separate
    # from the rounding discrepancy and render the union on the surface.
    bucket=((left&~held).cumsum(0)-1).clamp(0,2)
    pieces=sum(int(ink[bucket==i].any(0).sum()) for i in range(3))
    gap=pieces-pic["pixels"]
    prior=torch.cat((empty[:1],surface[:-1]))
    base=screen.float()/255.
    pigment=torch.tensor(r["paint"]).float()/255.
    base[:,2:16,104:124]=pigment[:,None,None]
    base[:,2:4,104:124]=240./255.
    base[:,14:16,104:124]=16./255.
    observed=[]
    for batch in torch.arange(len(time)).split(32):
        x,y=pos[batch].round().long().unbind(1)
        j=torch.arange(9)
        loc=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
        b=base.expand(len(batch),-1,-1,-1)
        raw=torch.where(prior[batch,None],pigment[None,:,None,None],b)
        pointer=torch.where(held[batch],.65,.98)[:,None,None]
        def shadow(rgb):
            return rgb.flatten(2).scatter(2,loc[:,None].expand(-1,3,-1),
                    pointer.expand(-1,3,9)).view_as(rgb)
        observed.append(torch.stack([readings(net,v) for v in (shadow(raw),shadow(b),raw)]))
    q=torch.cat(observed,dim=1)
    results={}
    for arm,y in zip(("as_seen","no_ink","no_cursor"),q,strict=True):
        low=y[:,3]<1.-1.e-5
        intrusion=y[:,:3].amax(1)>1.e-5
        def first(x):
            return int(time[x][0]) if x.any() else None
        results[arm]=dict(low=int(low.sum()),first=first(low),minimum=float(y[:,3].min()),
                     competitor=int(intrusion.sum()),first_other=first(intrusion),
                     on_down=int((low&left).sum()))
    return dict(steps=len(time),begin=t,pixels=pic["pixels"],union=int(surface[-1].sum()),
                overlap=pieces-int(surface[-1].sum()),pixel_gap=gap,**results)


def palette(net,world,k,r):
    # Ideal calibration, unoccluded first view and all the examiner's wells.
    # Recorded goal is privileged. This isolates the sensor from memory.
    frame=world.frames[k,ui.WELLS].float()/255.
    pigment=torch.from_numpy(ui.colour.SWATCH[r["goal"]]).float()/255.
    response=net.compare(pigment[None],frame[None])[0]
    codes=world.identity[k,ui.WELLS]
    loc=world.locations[k,ui.WELLS][codes==r["goal"]]
    assert len(loc)==1
    x,y=loc[0]
    target=response[y-3:y+4,x-3:x+4]
    inside=int((target>.5).sum())
    positive=int((response>.5).sum())
    return dict(on=inside,off=positive-inside,outside_mass=float(response.sum()-target.sum()),
                navigation=r["navigation"]["palette"])


@torch.no_grad()
def audit(a):
    path=ck.private(a.input)
    spec=json.loads((path/"settings.json").read_bytes())
    assert spec["arm"]=="base" and spec["n"]==40 and tuple(spec["origins"])==ui.HELD
    seed=spec["seed"]
    net,_=assembly.load(spec["checkpoint"],"cpu")
    torch.set_num_threads(1)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    tag=dict(input=a.input,seed=seed,checkpoint=spec["checkpoint"],privileged=True,usd=0,os_input=False)
    ck.record(folder/"settings.json",dict(**tag,at=now(),sources=ck.source()))
    sheets=[]
    wells=[]
    for origin in spec["origins"]:
        d=json.loads((path/f"desk_{origin}.json").read_bytes())
        _,_,_,mix=ui.colour.deck(origin,spec["n"])
        board=ui.screens(origin,mix,"base")
        for r in d["rows"]:
            if not r["positive"]:
                continue
            k=r["layout"]
            fields=dict(origin=origin,index=r["index"],first=r["first"],colour=r["actual"])
            if r["navigation"]["pencil"]:
                wells.append(dict(**fields,**palette(net,board,k,r)))
            if r["sheet"] is not None and "cursor" in r:
                sheets.append(dict(**fields,**reconstruct(net,board.frames[k,ui.SHEET],r)))
    summary=dict(wells=len(wells),reached=sum(w["navigation"] for w in wells),
           outside_misses=sum(not w["navigation"] and w["outside_mass"]>1. for w in wells),
           outside_hits=sum(w["navigation"] and w["outside_mass"]>1. for w in wells),
           no_calibration=sum(w["on"]<49 for w in wells),traces=len(sheets),
           rounded=sum(w["pixel_gap"]!=0 for w in sheets))
    for q in ("as_seen","no_ink","no_cursor"):
        for cond,err in (("pass",False),("miss",True)):
            seen=[r[q] for r in sheets if bool(r["first"])==err]
            summary["misses" if err else "passed"]=len(seen)
            for value in ("low","competitor"):
                summary[q+"_"+cond+"_"+value]=sum(r[value]>0 for r in seen)
    ck.record(folder/"audit.json",dict(**tag,summary=summary,sheets=sheets,wells=wells))
    print(a.input,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True)
    parser.add_argument("--name",required=True)
    audit(parser.parse_args())
