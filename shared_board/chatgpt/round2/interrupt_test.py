"""B1i. The same state receives an ordinary message in the middle of a movement."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_model import NAMES,MouseStream,Circuit
from interrupt_world import SALT,TIMING,KINDS,N,LATENCY,build
from lessons import WORK,save_json,load_json
from train import clock,setup
from contact_mark import summarize,pack
from paper import step


def advance(agent,state,hand,frame,n):
    # The image and utterance drive are constant until the next message.
    # The retinal state, pressure, hand and cursor update on every tick.
    eye = agent.net.sense(state,frame,agent.command_fixed)
    path = []
    for _ in range(n):
        move,v,press,state = agent.net.event(state,hand,eye,agent.motor_fixed,agent.visual)
        hand = step(hand,move,v)
        path.append(torch.cat((hand,(move>0)[:,None],(press>0)[:,None]),1))
    return state,hand,torch.stack(path,1).cpu().numpy()


def message(agent,lines,state,frame):
    turn,_ = agent.observe(lines,state,frame=frame)
    text,m = agent.generate(turn)
    return turn.state,dict(answers=text,finished=m["finished"])


def watch(path,target):
    events = summarize(path,target,np.zeros(2*N,dtype=np.int32))
    return dict(events=pack(events),paths=path[[0,N]].tolist())


def session(agent,inputs,when,order=KINDS):
    screen,a,b,lines,h = inputs
    initial = torch.as_tensor(screen.start,device=agent.device)
    show = screen.raster(np.ones((2*N,3),bool),agent.device)
    start = show if when=="moving" else torch.zeros_like(show)
    state,reply = message(agent,lines["first"],None,start)
    shared,at,early = advance(agent,state,initial,start,TIMING[when])
    result = dict(first={**reply,**watch(early,screen.goals(a))})
    # The copies below test immutability. All five continuations use
    # exactly shared and at from the live prefix, including no-message O.
    saved = [x.clone() for x in (*shared,at)]
    for k in order:
        if lines[k]:
            now,said = message(agent,lines[k],shared,start)
        else:
            now,said = shared,{}
        _,_,path = advance(agent,now,at,show,LATENCY)
        goal = screen.goals(b if k in "EI" else a)
        result[k] = {**said,**watch(path,goal)}
        assert all(torch.equal(x,y) for x,y in zip(saved,(*shared,at),strict=True))
    return result


@torch.inference_mode()
def run(names,device):
    from typing_test import load
    for name in names:
        assert name in NAMES
        cpu,stamp = load(name)
        agent = MouseStream(cpu.net.to(device).eval(),cpu.c)
        assert agent.net.edit.continuous and not agent.net.mute and not agent.net.blind
        inputs = build(int(name[1]))
        out = dict(name=name,identity=stamp,started=clock(),inputs=inputs[-1],
                   salt=SALT,timing=TIMING,ticks=LATENCY)
        for when in TIMING:
            out[when] = session(agent,inputs,when)
        out["ended"] = clock()
        save_json(WORK/f"B1i_{name}_interrupt_result.json",out,compact=True)
        print(clock(),name,"recorded")


@torch.inference_mode()
def check(device):
    from project import Spoken
    from interrupt_report import analyze
    c = Spoken(load_json(WORK/"practice.json"))
    inputs = build(1)
    for arm in "CG":
        agent = MouseStream(Circuit(arm,c,421).to(device).eval(),c)
        for when in TIMING:
            a = session(agent,inputs,when)
            b = session(agent,inputs,when,KINDS[::-1])
            assert a==b
            analyze(a,inputs,when,[])
        print(device,arm,"blank and visible starts, reversal of branches, event replay and counts checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--check",action="store_true")
    opt = ap.parse_args()
    setup(opt.device)
    if opt.check:
        check(opt.device)
    else:
        run(opt.names,opt.device)
