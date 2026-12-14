"""J2. Continuous simulation, raw pixels only. No cue after the instruction."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from project import Spoken
from train import setup,clock
from lessons import WORK,load_json,save_json
from compose_model import LayoutStream,load as earlier
from contact_model import Mouse,MouseStream,load
from contact_panels import SALTED,PANELS,N,LATENCY,world,validate
from contact_mark import summarize,mark,pack,application,check
from paper import step


def switch(state,agent):
    at = agent.net.hand.width
    old,new = state.motion[:,:at],state.motion[:,at:]
    assert new.numel()>0
    return state._replace(motion=torch.cat((old,new.roll(N,0)),1))


def observe(agent,row,kind):
    dev = agent.device
    n = len(row.lines)
    if kind=="B":
        display = torch.as_tensor(row.pixels,device=dev).float().reshape(n,-1,3)/255.
    else:
        display = row.screen.raster(np.ones((n,3),bool),dev)
    if kind=="blank":
        display.zero_()
    black = torch.zeros_like(display) if kind=="D" else display
    t,eye = agent.observe(row.lines,frame=black)
    replies,meta = agent.generate(t)
    # Keep the raw display and unrounded response. A change of retinal
    # input is a new event, not another question presented to the model.
    return t.state,display,black,replies,meta["finished"]


def input_at(start,lit,visible):
    return type(start)(*(torch.where(visible.view(-1,*([1]*(x.ndim-1))),y,x) for x,y in zip(start,lit)))


def act(agent,kind,row,state,display,black,mode):
    dev = agent.device
    hand = torch.as_tensor(row.screen.start,device=dev)
    arrive = torch.as_tensor(row.visible,device=dev)
    if mode=="exchange":
        state = switch(state,agent)
    initial = agent.net.sense(state,black,agent.command_fixed)
    lit = agent.net.sense(state,display,agent.command_fixed) if kind=="D" else initial
    duration = LATENCY+(int(max(row.visible)) if kind=="D" else 0)
    path = []
    if mode=="blind":
        agent.net.blind = True
    try:
        for i in range(duration):
            if kind=="X" and i==4:
                hand = torch.as_tensor(row.shift,device=dev)
            # The drive held since the message does not depend on hand
            # voltage, so a static frame has a constant spectral response.
            # Run the retinal, contact and movement updates on every tick.
            sight = input_at(initial,lit,arrive<=i) if kind=="D" else initial
            move,v,pressure,state = agent.net.event(state,hand,sight,agent.motor_fixed,agent.visual)
            hand = step(hand,move,v)
            path.append(torch.cat((hand,(move>0)[:,None],(pressure>0)[:,None]),1))
    finally:
        if mode=="blind":
            agent.net.blind = False
    return torch.stack(path,1).cpu().numpy()


def measure(agent,kind,row):
    state,display,black,spoken,end = observe(agent,row,kind)
    answer = dict(inputs=row.digest,replies=spoken,ended=end,delay=row.visible.tolist())
    story = dict(lines=[row.lines[k] for k in (0,N)],centres=row.screen.xy[0].tolist(),
                 start=row.screen.start[0].tolist(),shift=row.shift[0].tolist(),hue=int(row.hue[0]),paths={})
    modes = ["live"]
    if isinstance(agent.net,Mouse):
        modes += dict(F=["exchange"],D=["blind"],X=["blind"]).get(kind,[])
    to = row.screen.goals(row.hue)
    for mode in modes:
        path = act(agent,kind,row,state,display,black,mode)
        events = summarize(path,to,row.visible)
        out = mark(events,kind)
        if mode=="exchange":
            out["donor"] = mark(events,kind,True)
        if kind=="B":
            out["control"] = application(row,path)
        out["events"] = pack(events)
        answer[mode] = out
        story["paths"][mode] = path[[0,N]].astype(float).round(4).tolist()
    return answer,story


@torch.inference_mode()
def evaluate(name,d,p,device,prefix,source=None,salt=SALTED,build=world):
    c = Spoken(d)
    before = source is not None
    net,meta = (earlier if before else load)(name,c,device,source or prefix)
    agent = (LayoutStream if before else MouseStream)(net,c)
    result = dict(name=name,started=clock(),meta=meta,source=source or prefix,
                  salt=salt,trial=LATENCY,added=not before)
    examples = {}
    for kind in PANELS:
        row = build(p,kind,int(name[1]),salt)
        result[kind],examples[kind] = measure(agent,kind,row)
        print(clock(),prefix,name,kind,"recorded",flush=True)
    result["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_contact_examples.json",examples,compact=True)
    save_json(WORK/f"{prefix}_{name}_contact_result.json",result,compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="contact")
    ap.add_argument("--prefix",default="J2")
    ap.add_argument("--source")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    setup(opt.device)
    if opt.runs==["check"]:
        check()
        validate(p)
    else:
        stages = dict(all=["alias","pictures","retention","follow","sessions"],
                      cpu=["language","memory"],vision=["sequence"])
        for name in opt.runs:
            for mode in stages.get(opt.stage,[opt.stage]):
                if mode=="contact":
                    evaluate(name,d,p,opt.device,opt.prefix,opt.source)
                elif mode=="both":
                    from compose_test import evaluate as combine
                    combine(name,d,opt.device,opt.prefix,None,load,MouseStream)
                elif mode=="layout":
                    from spatial_test import evaluate as layout
                    layout(name,d,p,opt.device,opt.prefix,load,MouseStream)
                elif mode=="route":
                    from route_test import evaluate as route
                    route(name,d,opt.device,opt.prefix,load,MouseStream)
                elif mode=="social":
                    from social_test import evaluate as exchange
                    exchange(name,d,p,opt.device,opt.prefix,opt.prefix,load,MouseStream)
                elif mode=="alias":
                    from alias_test import evaluate as alias
                    alias(name,d,Spoken(d),opt.device,opt.prefix,load,MouseStream)
                else:
                    from integrated_test import run
                    run([name],mode,opt.device,opt.prefix,load,MouseStream)
