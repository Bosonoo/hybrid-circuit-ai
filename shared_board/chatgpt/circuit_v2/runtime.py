"""Repeat a pure simulator tick on the GPU with immutable graph topology.

The circuit receives only Observation, State. The practice teacher and
simulator are evaluated after it. Capturing CUDA computation saves launch
overhead. There is no hidden recurrent memory in a compiled program.
"""
from typing import NamedTuple

import torch

import contract as io
import world
from sensor import Packet


class Context(NamedTuple):
    live: tuple
    body: tuple
    teacher: tuple
    tick: torch.Tensor


class Targets(NamedTuple):
    velocity: torch.Tensor
    move: torch.Tensor
    gaze: torch.Tensor
    present: torch.Tensor
    distance: torch.Tensor


class Trace(NamedTuple):
    cursor: torch.Tensor
    v: torch.Tensor
    move: torch.Tensor
    location: torch.Tensor
    strength: torch.Tensor
    presses: torch.Tensor
    keys: torch.Tensor
    actual: torch.Tensor
    wheels: torch.Tensor
    drive: torch.Tensor
    step: torch.Tensor


def tensors(xs):
    if isinstance(xs,torch.Tensor):
        yield xs
    else:
        for x in xs:
            yield from tensors(x)


def copy(dst,src):
    for x,y in zip(tensors(dst),tensors(src),strict=True):
        x.copy_(y)


def stack(records):
    cls=type(records[0])
    return cls(*(torch.stack(values,1) for values in zip(*records,strict=True)))


def first(net,scene):
    body=io.rest(scene.start)
    return Context(net.initial(len(scene.start)),body,world.begin(body),torch.zeros_like(scene.kind))


def rollout_step(net,ctx,scene,control,mode="learned"):
    state,body,teacher,tick=ctx
    obs=world.picture(scene,tick,body)
    y,new,p=net.tick(obs,state,cut=mode=="cut")
    request=io.propose(y,body)
    # Everything below is either an instrument, teacher or environment.
    # Nothing is returned to the policy other than the next observation.
    hidden=world.truth(scene,tick)[0]
    teacher,tv,enable=world.teach(hidden,body,teacher)
    tgt=Targets(tv,enable.float(),((hidden.centre-state.retina.gaze)/24.).clamp(-1.,1.),
                hidden.present.float(),(hidden.centre-body.cursor).norm(dim=-1))
    if mode in ("fixed","ideal","teacher"):
        if mode=="fixed":
            step=world.fixed(new.retina.centre,(new.retina.strength>.008)&
                        (p.optical[:,23]<.55),body.cursor)
        elif mode=="ideal":
            step=world.fixed(hidden.centre,hidden.present,body.cursor)
        else:
            step=tv
        request=io.Command(step.norm(dim=-1)>0,step,body.buttons*0.,body.keys*0.,tick*0.)
    if mode in ("offset","noise"):
        if mode=="offset":
            noise=torch.stack((request.velocity[:,1],-request.velocity[:,0]),1)*.02
        else:
            k=tick.float()+torch.arange(len(tick),device=tick.device)*191.
            noise=torch.stack((torch.sin(k*17.1),torch.cos(k*13.7)),1)*.12
    else:
        noise=None
    safe=io.veto(request,torch.ones_like(control))
    applied=io.apply(body,safe,perturb=noise)
    trace=Trace(applied.cursor,applied.displacement,request.move,new.retina.centre,
                new.retina.strength,request.buttons,request.keys.abs().sum(-1),
                safe.buttons,request.wheel,y.drives,tick)
    # Teacher-forced streams are selected only in training.
    if mode=="train":
        demo=world.replace_body(body,tv)
        applied=io.Body(*(torch.where(control[:,None],x,y) for x,y in zip(applied,demo)))
    return Context(new,applied,teacher,tick+1),p,tgt,trace


class Runner:
    """A replay uses the current parameters, including on optimizer updates."""
    def __init__(self,net,scene,mode="learned",graph=True):
        self.net=net
        self.mode=mode
        self.record=None
        self.ctx=io.detach(first(net,scene),True)
        self.scene=io.detach(scene,True)
        self.control=torch.ones_like(scene.kind,dtype=torch.bool)
        if graph and scene.kind.is_cuda:
            self.capture()

    @torch.no_grad()
    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._eager()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.outputs=self._eager()
        self.record=graph

    def _eager(self):
        updated,p,y,tr=rollout_step(self.net,self.ctx,self.scene,self.control,self.mode)
        copy(self.ctx,updated)
        return p,y,tr

    @torch.no_grad()
    def setup(self,scene,ctx,roll=None):
        copy(self.ctx,ctx)
        copy(self.scene,scene)
        if roll is None:
            self.control.fill_(True)
        else:
            self.control.copy_(roll)

    @torch.no_grad()
    def advance(self):
        if self.record is None:
            return self._eager()
        self.record.replay()
        return self.outputs

    @torch.no_grad()
    def collect(self,steps,train):
        # Allocate time records outside the graph. Reusing graph outputs
        # cannot alias two stored ticks. Copy the persistent state once.
        p0,y0,r0=self.advance()
        sample=(*p0,*y0,r0.v,r0.move,r0.drive,r0.actual,r0.keys,self.ctx.body.displacement) if train else r0
        buffers=[v.new_empty((steps,*v.shape)) for v in sample]
        for t in range(steps):
            if t:
                p,y,tr=self.advance()
                sample=(*p,*y,tr.v,tr.move,tr.drive,tr.actual,tr.keys,self.ctx.body.displacement) if train else tr
            for dest,value in zip(buffers,sample,strict=True):
                dest[t].copy_(value)
        batch=[x.transpose(0,1).contiguous() for x in buffers]
        if not train:
            return Trace(*batch)
        return Packet(*batch[:3]),Targets(*batch[3:8]),dict(zip(
            ("velocity","decisions","drives","buttons","keys","applied"),batch[8:],strict=True))
