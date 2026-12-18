"""Audit movement at the first change of view using stored development tapes."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from alias_run import proof
import assembly
import canvas_scene as desktop
import checkpoint as ck
from duet import D
import mid_test as m
from open_story import stories,Live,Return,Stitch,Focus,Timed,Loaded
import paper_window as w
from trainer import now
from visit_full import fp,read


ORIGIN=15331517


def snapshot(folder,origin):
    d=json.loads((ck.private(folder)/f"cut_{origin}.json").read_bytes())
    assert d["origin"]==origin and d["sha256"]==fp(d["snapshot"])
    with torch.serialization.safe_globals([m.State,m.Pause,m.Talk,m.Active,m.Arm,m.app.State,
                                           m.app.Board,m.app.Events,Live,Return,Stitch,Focus,Timed,Loaded]):
        item=read(d["snapshot"],"cpu")
    assert d["board"]==proof(item["world"].frames) and item["origin"]==origin
    assert d["all_up"] and proof(item["sim"].raster)==d["ink"]
    return item,d


def sample(folder,origin):
    item,report=snapshot(folder,origin)
    net,config=assembly.load(item["checkpoint"],"cuda")
    assert item["digest"]==fp(item["checkpoint"]) and config["stamp"]==item["stamp"]
    layouts=stories(origin,"describe")
    stage=desktop.Desktop(origin,len(layouts),"cuda")
    pad=desktop.Pad(stage)
    prompt=pad.image([q["ask"] for q in layouts],origin+7049)
    assert proof(prompt.frame)==report["prompt"]
    # Regenerate just the entering blank frame. Position, held inputs and
    # previous displacement are taken from the frozen simulator snapshot.
    cut=item["cut_body"]
    body=type(cut)(*(v.to("cuda") for v in cut))
    state=w.initial(net,prompt,item["sim"])._replace(body=body)
    obs,_,_=pad.observe(prompt,state)
    measured=net.locate(obs.pixels.mean(1,keepdim=True)).cpu()
    travel=obs.displacement.cpu()
    rail=state.live.slow.flatten(1)[:,D+3:D+5]
    log=item["events"]
    out=[]
    for i in range(len(layouts)):
        end=int(item["stopped"][i])
        show=(log.window[i,:end]==m.app.old.SHEET).nonzero()[0,0].item()
        start=log.after[i,show-1] if show else item["initial"][i]
        stop=log.after[i,end-1]
        assert torch.equal(stop,cut.cursor[i])
        assert (stop-log.after[i,end-2]-travel[i]).abs().max()<.00015
        full=stop-start
        offset=full-rail[i]
        side=float(measured[i,2])
        predict=travel[i]*(1.-16./side)
        out.append(dict(index=i,end=end,first=show,dx=float(travel[i,0]),dy=float(travel[i,1]),
                  visible=bool(measured[i,5]>.5),size=side,confidence=float(measured[i,3]),
                  x=float(full[0]),y=float(full[1]),ex=float(offset[0]),ey=float(offset[1]),
                  distance=float(offset.norm()),estimate=float(predict.norm()),
                  original_gap=float((offset-predict).norm())))
    return dict(previous=folder,origin=origin,checkpoint=item["checkpoint"],sha256=item["digest"],
                cut=report["sha256"],rows=out,max_error=max(r["original_gap"] for r in out),
                max_distance=max(r["distance"] for r in out))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(at=now(),origins=[ORIGIN],inputs=a.inputs,sources=ck.source(),
                                device="cuda",os_input=False,usd=0.,updates=0))
    for src in a.inputs:
        stats=sample(src,ORIGIN)
        print(src,round(stats["max_error"],6),round(stats["max_distance"],6),
              [(x["size"],x["visible"]) for x in stats["rows"]],flush=True)
        ck.record(folder/(src+".json"),stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--inputs",nargs="+",required=True)
    run(p.parse_args())
