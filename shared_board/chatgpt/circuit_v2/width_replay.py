"""Replay the actual beginning. Inspect one-tick alternatives, never apply them."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from alias_run import proof
import assembly
import checkpoint as ck
import contract as io
import desk
import desk_ui
import mini_windows as ui
from rearm import WEAR
from trainer import now
import two_ui
from visit_full import fp
from width_trials import Trial
import width_world as lab


class Ready(Exception):
    pass


class Prefix:
    def run(self,board,entry,steps):
        self.board=board
        self.entry=entry
        raise Ready


def capture(net,device,origin,n,k):
    trial=Trial(net,device,n)
    trial.scene=Prefix()
    try:
        trial.panel(origin,k,"check" if n==8 else "dev")
    except Ready:
        return trial.scene.board,trial.scene.entry
    raise AssertionError("No real session")


def sample(net,obs,st,option):
    hook=None
    if option=="new":
        initial=net.initial(len(obs.cursor)).retina
        st=st._replace(retina=initial._replace(activity=st.retina.activity))
    if option=="small":
        def squash(m,x,y):
            return torch.where(desk.responsive(y)<.5,torch.zeros_like(y),y)
        hook=net.surroundings.register_forward_hook(squash)
    try:
        y,live,packet=net.tick(obs,st)
    finally:
        if hook:
            hook.remove()
    return y,live,packet


def inspect(net,board,state,t,indices,option):
    obs=two_ui.observe(board,state)
    if option=="cursor":
        full=board.frames[:,ui.TOOLS].float()/255.
        obs=obs._replace(pixels=torch.where((desk_ui.view(state)==ui.TOOLS)[:,None,None,None],
                                            full,obs.pixels))
    y,live,_=sample(net,obs,state.live,option)
    cmd=io.propose(y,state.body)
    lane=torch.cat(desk.currents(live),1)
    eye=live.retina
    raw=io.speed(y.drives)
    values=[]
    for i in indices:
        values.append(dict(i=i,tick=t,mode=option,window=int(desk_ui.view(state)[i]),
                xy=obs.cursor[i].tolist(),delta=obs.displacement[i].tolist(),
                permit=float(live.arm.permit[i]),evidence=lane[i].tolist(),
                centre=eye.centre[i].tolist(),attention=eye.gaze[i].tolist(),
                elapsed=float(eye.clock[i]),strength=float(eye.strength[i]),
                wear=float(eye.activity[i,WEAR]),predicted=raw[i].tolist(),
                move_gate=float(y.drives[i,-1]),applied_proposal=cmd.velocity[i].tolist(),
                moved=bool(cmd.move[i]),pressed=float(y.pressure[i,0]),contact=bool(cmd.buttons[i].any()),
                key=bool(cmd.keys[i].any())))
    return values,live,cmd


@torch.no_grad()
def run(a):
    held=ck.private(a.previous)
    cfg=json.loads((held/"settings.json").read_bytes())
    prior=json.loads((held/f"tools_{a.origin}_{a.arm}.json").read_bytes())
    assert cfg["digest"]==fp(cfg["checkpoint"])
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    settings=dict(previous=a.previous,seed=cfg["seed"],origin=a.origin,arm=a.arm,checkpoint=cfg["checkpoint"],
         digest=cfg["digest"],steps=112,at=now(),sources=ck.source(),device=a.device,
         label_probe=True,os_input=False,usd=0)
    ck.record(folder/"settings.json",settings)
    net,_=assembly.load(cfg["checkpoint"],a.device)
    board,state=capture(net,a.device,a.origin,cfg["layouts"],a.arm)
    assert proof(board.frames)==prior["frames"]
    indices=[r["i"] for r in prior["examples"] if r["i"]<cfg["layouts"]*2]
    xy=[]
    fingers=[]
    trace=[]
    for t in range(112):
        rows,live,cmd=inspect(net,board,state,t,indices,"actual")
        trace+=rows
        if t in (55,62,80,110):
            for variant in ("small","new","cursor"):
                trace+=inspect(net,board,state,t,indices,variant)[0]
        state,_,_=lab.apply(board,state,live,cmd)
        xy.append(state.body.cursor)
        fingers.append(state.side)
    points=torch.stack(xy,1)
    actual=torch.stack(fingers,1)
    matches=[]
    for q in prior["examples"]:
        i=q["i"]
        if i not in indices:
            continue
        p=torch.tensor(q["xy"][:112],device=a.device)
        z=torch.tensor(q["fingers"][:112],device=a.device)
        max_gap=float((p-points[i]).norm(dim=1).max())
        same=torch.equal(z,actual[i])
        diff=prior["rows"][i]["first"]
        matches.append(dict(i=i,gap=max_gap,same=same,first=diff,matched=same and max_gap<=.1))
    ck.record(folder/"signals.json",dict(rows=trace,matches=matches))
    print(a.name,matches,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",required=True)
    p.add_argument("--arm",choices=("base","reverse"),default="base")
    p.add_argument("--origin",type=int,default=lab.CHECK)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--name",required=True)
    run(p.parse_args())
