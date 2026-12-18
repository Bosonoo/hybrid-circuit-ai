"""Stale-frame regression on original cards and free-moving simulations."""
import torch

import contract as io
import keyworld as keys
import world
from runtime import copy


class Exposure(keys.Deck):
    age=None
    def observe(self,task,s,mix=False):
        obs,image,active,letter=super().observe(task,s,mix)
        if self.age is not None:
            obs=obs._replace(age=torch.where(task.negative==3,self.age,obs.age))
        return obs,image,active,letter


class Log:
    # Observer for one simulated transition. The command is never
    # supplied as a target or used for choosing a different key.
    def __init__(self,net):
        self.net=net

    def tick(self,obs,live):
        y,state,packet=self.net.tick(obs,live)
        self.output=y
        return y,state,packet


class Card(keys.Loop):
    def __init__(self,net,deck,task,free):
        self.free=free
        super().__init__(net,deck,task)

    def step(self):
        before=self.state.body
        log=Log(self.net)
        updated,row,_=keys.step(log,self.deck,self.task,self.state,self.control)
        attempt=io.propose(log.output,before)
        if self.free:
            after=io.apply(before,attempt)._replace(keys=updated.body.keys)
            updated=updated._replace(body=after)
        distance=updated.body.displacement.norm(dim=1)
        copy(self.state,updated)
        return torch.cat((row,distance[:,None]),1),distance[:,None]


def observe(net,scene,body,live,clock):
    obs=world.picture(scene,clock,body)
    y,after,_=net.tick(obs,live)
    cmd=io.propose(y,body)
    real=io.apply(body,cmd)
    forbidden=cmd.keys.bool().any(1)|cmd.buttons.bool().any(1)|cmd.wheel.ne(0)
    track=torch.stack((cmd.move,forbidden,obs.fresh,real.displacement.norm(dim=1),
                       body.displacement.norm(dim=1),obs.age),1)
    return real,after,torch.cat((track,real.cursor),1)


class Delayed:
    def __init__(self,net,scene):
        self.net=net
        self.scene=scene
        self.body=io.rest(scene.start.clone())
        self.live=net.initial(len(scene.start))
        self.clock=torch.zeros_like(scene.kind)
        self.graph=None
        if self.clock.is_cuda:
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                self.trace=self.step()
            self.graph=graph

    def step(self):
        body,live,out=observe(self.net,self.scene,self.body,self.live,self.clock)
        copy(self.live,live)
        copy(self.body,body)
        self.clock.add_(1)
        return out

    def run(self,n=120):
        self.clock.zero_()
        copy(self.body,io.rest(self.scene.start))
        copy(self.live,self.net.initial(len(self.clock)))
        samples=[]
        for k in range(n):
            if self.graph is None:
                value=self.step()
            else:
                self.graph.replay()
                value=self.trace
            samples.append(value.clone())
        return torch.stack(samples,1)
