"""Optional replay of the same policy. The world, teacher and grader stay eager."""
import torch
import contract as io
from runtime import copy


def clone(record):
    # Copy before the next replay. The observer needs the previous live
    # state even after the following frame has started.
    return tuple(io.detach(v,True) for v in record)


class Runner:
    def __init__(self,step,stamp):
        self.step=step
        self.stamp=stamp
        self.graph=None
        self.blocked=False
        self.audit=[]

    def capture(self,net,obs,state,body):
        self.obs,self.state,self.body=clone((obs,state,body))
        def run():
            return self.step(net,self.obs,self.state,self.body)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.result=run()
        self.graph=graph
        self.net=net

    def __call__(self,net,obs,state,body,tick):
        if tick==0:
            self.audit.append(dict(compared=0,mismatch=None,replayed=0))
        if self.blocked:
            return self.step(net,obs,state,body)
        if self.graph is None:
            self.capture(net,obs,state,body)
        assert net is self.net
        for a,b in zip((self.obs,self.state,self.body),(obs,state,body),strict=True):
            copy(a,b)
        self.graph.replay()
        current=clone(self.result)
        row=self.audit[-1]
        if tick<10:
            original=self.step(net,obs,state,body)
            row["compared"]+=1
            if self.stamp(original)!=self.stamp(current):
                self.blocked=True
                row["mismatch"]=tick
                return original
        row["replayed"]+=1
        return current
