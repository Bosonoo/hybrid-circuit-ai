"""Replay stored physical trajectories with different *observed* light.

The path, pigment and mask are privileged diagnostics, never online data.
Compute disagreement with recorded voltages to catch reconstruction errors.
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter

import torch
from alias_visits import history
import assembly
import checkpoint as ck
from desk import responsive,rough
from ink_board import draw
import mini_windows as ui
from surface_light import middle
from trainer import now
from visit_full import fp


def readings(net,frame,probe=rough):
    return responsive(net.surroundings(probe(frame)))


def count(y,down,first):
    level=y[:,3]
    x=level<.99999
    stop=level<=.5
    rival=y[:,:3].amax(1)
    return dict(low=int(x.sum()),off=int(stop.sum()),held=int((stop&down).sum()),
           first=first+int(x.float().argmax()) if x.any() else None,
           mean=float(level.mean()),minimum=float(level.min()),
           rival=int((rival>0.).sum()),high=float(rival.max()),
           never=int(((rival<=.00001)&~x).all()))


def restore(net,r,s,screen):
    ix=torch.tensor(s["windows"])==ui.SHEET
    t=ix.int().argmax().item()
    assert t>=1 and ix[t:].all()
    down=torch.tensor(s["applied"],dtype=torch.bool)[t:]
    held=torch.cat((down[:1]&False,down[:-1]))
    xy=torch.tensor(s["xy"])[t-1:]
    before=torch.where(held[:,None],xy[:-1],xy[1:])
    ink=draw(torch.zeros(len(down),128,128,dtype=torch.bool),before,xy[1:],down)
    surface=ink.byte().cummax(0).values.bool()
    recorded=torch.zeros(128*128,dtype=torch.bool)
    for plane in s["pixels"]:
        recorded[plane]=True
    gap=int((surface[-1].flatten()!=recorded).sum())
    assert recorded.sum()==r["ink"]["pixels"]
    prior=torch.cat((surface[:1]&False,surface[:-1]))
    light=torch.tensor(s["light"])[t:]
    intended=light[:,1:2]
    measured=light[:,2:6]
    base=screen.float()/255.
    pigment=torch.tensor(r["paint"]).float()/255.
    base[:,4:14,104:124]=pigment[:,None,None]
    base[:,2:4,104:124]=240./255.
    base[:,14:16,104:124]=16./255.
    signals=[]
    for indices in torch.arange(len(down)).split(32):
        x,y=xy[indices].round().long().unbind(1)
        j=torch.arange(9)
        where=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
        blank=base.expand(len(indices),-1,-1,-1)
        filled=torch.where(prior[indices,None],pigment[None,:,None,None],blank)
        cursor=torch.where(held[indices],.65,.98)[:,None,None]
        def render(rgb):
            return rgb.flatten(2).scatter(2,where[:,None].expand(-1,3,-1),
                   cursor.expand(-1,3,9)).view_as(rgb)
        image=render(filled)
        fields=[readings(net,v) for v in (image,render(blank),filled,blank)]
        fields.append(readings(net,image,middle))
        signals.append(torch.stack(fields))
    scores=torch.cat(signals,1)*intended[None]
    report={k:count(value,down,t) for k,value in zip(
        ("seen","no_ink","no_cursor","receipt","median"),scores,strict=True)}
    delta=(scores[0]-measured).abs()
    return dict(index=r["id"],started=t,ticks=len(down),colour=r["paint"],pixels=r["ink"]["pixels"],
           gap=gap,error=float(delta.max()),deviation=int((delta.amax(1)>.0001).sum()),
           early=r["ink"]["early"],miss=r["ink"]["miss"],held=r["ink"]["held"],
           stable=r["ink"]["physical"],actual=count(measured,down,t),**report)


def negatives(net,screen):
    ref=torch.arange(6)!=ui.SHEET
    view=screen.frames[:,ref].flatten(0,1).float()/255.
    truth=torch.eye(6)[:,:4][ref].repeat(len(screen.frames),1)
    results=[]
    for mode,probe in (("mean",rough),("median",middle)):
        y=readings(net,view,probe)
        results.append(dict(mode=mode,n=len(view),exact=int(((y-truth).abs().amax(1)<.00001).sum()),
            lost=int(((y<.5)&(truth>0.)).any(1).sum()),extra=int(((y>.5)&(truth==0.)).any(1).sum()),
            paper=int((y[:,3]>.0).sum())))
    return results


@torch.no_grad()
def examine(a):
    source=ck.private(a.input)
    setup=json.loads((source/"settings.json").read_bytes())
    assert setup["arm"]=="base" and setup["n"]==32 and not setup["os_input"]
    net,_=assembly.load(setup["checkpoint"],"cpu")
    assert setup["digest"]==fp(setup["checkpoint"])
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(input=a.input,seed=setup["seed"],checkpoint=setup["checkpoint"],
             device="cpu",os_input=False,privileged=True,usd=0)
    ck.record(root/"settings.json",dict(**info,sources=ck.source(),at=now()))
    paths=[]
    controls=[]
    for origin in setup["origins"]:
        panel=json.loads((source/f"house_{origin}.json").read_bytes())
        h=history(origin,32)
        scene=ui.screens(origin+100003,h["stage2"]["mix"],"base")
        samples={s["id"]:s for s in panel["examples"]}
        rows=[r for r in panel["rows"] if r["required"] and r["ink"]["pixels"]]
        bad=[r for r in rows if r["ink"]["miss"]]
        good=[r for r in rows if r["ink"]["physical"] and r["id"] in samples]
        assert all(r["id"] in samples for r in bad)
        for r in bad+good[:2]:
            frame=scene.frames[r["layout"],ui.SHEET]
            v=restore(net,r,samples[r["id"]],frame)
            paths.append(dict(origin=origin,**v))
            print(origin,r["id"],v["miss"],v["gap"],round(v["error"],6),
                  [(k,round(v[k]["minimum"],3),round(v[k]["high"],3))
                   for k in ("seen","no_ink","median")],flush=True)
        controls.extend(dict(origin=origin,**r) for r in negatives(net,scene))
    scores=dict(traces=len(paths),bad=sum(v["miss"] is not None for v in paths),
                pixel_discrepancy=sum(v["gap"] for v in paths),
                deviating_ticks=sum(v["deviation"] for v in paths),
                maximum=max(v["error"] for v in paths))
    ck.record(root/"sheet_audit.json",dict(**info,paths=paths,controls=controls,summary=scores))
    print(scores,controls,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--input",required=True)
    cli.add_argument("--name",required=True)
    examine(cli.parse_args())
