"""Execute the whole fixed-shape one-item transition in a CPU graph.

Only tensors are dynamic arguments. Every state tensor is returned and
passed back in. The graph is never read back from an untrusted source.
"""
from pathlib import Path
from contextlib import nullcontext
from collections import Counter
import argparse
import sys
import time
import warnings
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
import assembly
import checkpoint as ck
import contract as io
from runtime import tensors
from interleave import transform
import world
from trainer import now
from timing import distribution
from visit_full import fp


def unpack(prototype,xs):
    if torch.is_tensor(prototype):
        return next(xs)
    return type(prototype)(*(unpack(x,xs) for x in prototype))


def body(obs):
    return io.Body(obs.cursor,obs.displacement,obs.buttons,obs.keys,torch.zeros_like(obs.cursor))


class Step(nn.Module):
    def __init__(self,net,template):
        super().__init__()
        self.net=net
        self.template=template

    def forward(self,*values):
        p=iter(values)
        obs,st=[unpack(t,p) for t in self.template]
        y,st=self.net(obs,st)
        cmd=io.propose(y,body(obs))
        return (*cmd,*y,*tensors(st))


class Tick:
    def __init__(self,net,obs,mode):
        self.template=net.initial(1)
        self.base=Step(net,(obs,self.template)).eval()
        args=tuple(tensors((obs,self.template)))
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            if mode=="eager":
                self.program=self.base
            else:
                program=torch.jit.trace(self.base,args,strict=True,check_trace=False)
                self.program=torch.jit.freeze(program,optimize_numerics=False)
        self.meta=dict(mode=mode,setup=time.perf_counter()-t,n_inputs=len(args),n_state=len(tuple(tensors(self.template))),
                       messages=dict(Counter(e.category.__name__ for e in observed)))
        print(self.meta,flush=True)

    def __call__(self,obs,state):
        result=self.program(*obs,*tensors(state))
        j,k=len(io.Command._fields),len(io.Output._fields)
        return (io.Command(*result[:j]),io.Output(*result[j:j+k]),
                unpack(self.template,iter(result[j+k:])))


class Check:
    def __init__(self,net,step):
        self.net=net
        self.step=step
        self.ticks=0
        self.gap=0.
        self.events=True
        self.keys=0
        self.down=0
        self.moving=0

    def compare(self,obs,st,other):
        original,new=self.net(obs,st)
        cmd=io.propose(original,body(obs))
        action,out,d=self.step(obs,other)
        for a,b in zip((cmd.move,cmd.buttons,cmd.keys,cmd.wheel),(action.move,action.buttons,action.keys,action.wheel)):
            if not torch.equal(a,b):
                self.events=False
        for x,y in zip(tensors((original,new,cmd)),tensors((out,d,action)),strict=True):
            if not torch.equal(x,y):
                if x.is_floating_point():
                    gap=float((x-y).abs().max())
                    if not np.isfinite(gap):
                        raise ArithmeticError("non-finite transition")
                    self.gap=max(self.gap,gap)
                else:
                    self.events=False
        self.ticks+=1
        self.keys+=int(bool(cmd.keys.any()))
        self.down+=int(bool(cmd.buttons.any()))
        self.moving+=int(bool(cmd.move.any()))
        return new,d,cmd

    def score(self):
        return dict(ticks=self.ticks,max_error=self.gap,events_exact=self.events,
                    keys=self.keys,buttons=self.down,moving=self.moving,
                    passed=self.events and self.gap<=1.e-6)


def first(x):
    return transform(x,lambda z:z[:1].clone())


def vary(net,step,origin):
    import paper_window as w
    import word_world as text
    import ink_board as pen
    import draft_test
    import coloured_canvas as colour
    import swatch
    import surface as ui
    import linger
    import wave_school
    check=Check(net,step)
    pad=w.Pad("cpu")
    st=net.initial(1)
    d=io.detach(st,True)
    # Generate a real page and echo sequence without an external label
    # being visible to either version of the one-tick function.
    prompt="Q: My favourite colour is blue.\nA: "
    for i,string in enumerate((prompt,"Tap my favourite colour now.",
                               wave_school.partition(origin,8,True,True)[0][0])):
        if i==2:
            task=first(swatch.layout(origin,2,"cpu"))
            surface=ui.start(net,task,live)
            for t in range(88):
                obs,_=linger.observe(task,surface)
                if t in (4,5,31):
                    obs=obs._replace(fresh=obs.fresh&False,age=obs.age+.1)
                st,d,cmd=check.compare(obs,surface.live,d)
                surface=surface._replace(live=st,t=surface.t+1,body=io.apply(surface.body,cmd))
            live=surface
        frame=first((pad.image if i==0 else lambda s,o:text.sheet(pad,s,o))([string]*4,origin+i))
        live=w.initial(net,frame,None if i==0 else live)
        for _ in range(160 if not i else text.FRAMES):
            obs,_,_=pad.observe(frame,live)
            st,d,cmd=check.compare(obs,live.live,d)
            if i==0:
                live,_=w.advance(net,pad,frame,live)
            else:
                live=live._replace(live=st,t=live.t+1,previous=obs.pixels[:,0].clone(),
                                   body=io.apply(live.body,cmd))
    # The body here is the one reached by the actual selection above.
    board=first(draft_test.surface("cpu",origin,4)[0])
    board=colour.brush(board,torch.tensor([-1]))
    scene=pen.blank(live)
    for j in range(105):
        obs,_=colour.observe(board,scene)
        st,d,cmd=check.compare(obs,scene.live,d)
        b=io.apply(scene.body,cmd)
        mark=pen.draw(scene.canvas,scene.body.cursor,b.cursor,cmd.buttons[:,0]>0)
        scene=scene._replace(live=st,body=b,t=scene.t+1,canvas=mark)
    return check.score()


def paced_guard(cmd):
    if cmd.buttons.any() or cmd.keys.any() or cmd.wheel.any():
        raise RuntimeError("unexpected button, key or wheel in paced reach")
    if not torch.isfinite(cmd.velocity).all():
        raise FloatingPointError("non-finite paced reach")


def motion(net,step,seed,ticks,dest,pace=False,compare=False):
    compare=Check(net,step) if compare else None
    start=world.make(761111,[world.EMPTY],"cpu","dev")
    b=io.rest(start.start)
    frame=world.picture(start,start.kind,b)
    st=net.initial(1)
    alt=io.detach(st,True)
    for _ in range(64):
        if compare:
            st,alt,_=compare.compare(frame,st,alt)
        else:
            cmd,_,st=step(frame,st)
            if pace:
                paced_guard(cmd)
    wall=time.perf_counter()
    values=[]
    costs=[]
    elapsed=[]
    lateness=[]
    attempted=0
    for j in range(ticks//125):
        kind=world.COLD if not j else world.LATER
        panel=world.make(seed+10*j,[kind],"cpu","dev",j%2,j%4==1)
        pre=int(panel.appear[0])
        goal=panel.target[0,0]
        distances=[]
        moved=0
        for t in range(125):
            boundary=wall+.02*(j*125+t)
            if pace:
                delta=boundary-time.perf_counter()
                if delta>0:
                    time.sleep(delta)
            begin=time.perf_counter()
            obs=world.picture(panel,torch.tensor([t]),b)
            seen=time.perf_counter()
            if compare:
                st,alt,cmd=compare.compare(obs,st,alt)
            else:
                cmd,_,st=step(obs,st)
            if pace:
                paced_guard(cmd)
            done=time.perf_counter()
            b=io.apply(b,cmd)
            finished=time.perf_counter()
            costs.append(1000.*(done-seen))
            elapsed.append(1000.*(finished-begin))
            if pace:
                lateness.append(1000.*(finished-boundary))
            attempted+=int(bool(cmd.buttons.any() or cmd.keys.any() or cmd.wheel.any()))
            moved+=int(t<pre and cmd.move[0])
            distances.append(float((b.cursor[0]-goal).norm()))
        item=dict(i=j,low=j%4==1,hit=min(distances[pre:pre+100])<=1.5,
                  hold=float(np.median(distances[pre+99:])),quiet=not moved,
                  time_ms=distribution(costs[-125:]))
        values.append(item)
        if compare is None:
            ck.log(dest/"progress.jsonl",item)
            if j%120==119:
                print(j+1,distribution(costs[-15000:]),flush=True)
    if compare:
        return compare.score()
    rate=lambda v:100.*sum(x["hit"] for x in v)/len(v)
    return dict(host=distribution(costs),including_render=distribution(elapsed),
                including_wakeup=distribution(lateness) if pace else None,attempts=attempted,
                hits=sum(x["hit"] for x in values),quiet=sum(x["quiet"] for x in values[1:]),
                elapsed=time.perf_counter()-wall,first=rate(values[:120]),last=rate(values[-120:]),
                drift=rate(values[:120])-rate(values[-120:]),endurance=len(values)==5760 and pace)


@torch.no_grad()
def run(a):
    assert a.ticks>0 and a.ticks%125==0
    net,d=assembly.load(a.checkpoint,"cpu")
    net.eval().requires_grad_(False)
    net.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),at=now(),
              seed=net.core.seed,ticks=a.ticks,trial_seed=a.seed,pace=a.pace,mode=a.mode,
              verify=a.verify,device="cpu",usd=0,os_input=False,sources=ck.source()))
    warm=world.make(761111,[world.EMPTY],"cpu","dev")
    frame=world.picture(warm,warm.kind,io.rest(warm.start))
    step=Tick(net,frame,a.mode)
    ck.record(folder/"build.json",step.meta)
    with torch.jit.optimized_execution(False) if a.mode=="plain" else nullcontext():
        result=motion(net,step,a.seed,a.ticks,folder,a.pace)
        ck.record(folder/"timing.json",result)
        print(result,flush=True)
        if a.verify:
            checks=dict(motor=motion(net,step,a.seed,a.ticks,folder,compare=True))
            for origin in (12310123,12330127):
                checks[str(origin)]=vary(net,step,origin)
                print(origin,checks[str(origin)],flush=True)
            ck.record(folder/"validation.json",checks)
            assert all(row["passed"] for row in checks.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--ticks",type=int,default=3000)
    parser.add_argument("--seed",type=int,default=765401)
    parser.add_argument("--mode",choices=("graph","plain","eager"),default="graph")
    parser.add_argument("--pace",action="store_true")
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args())
