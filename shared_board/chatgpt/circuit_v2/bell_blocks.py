"""Optional batched state copies. No grading or environment in the CUDA graph."""
from collections import defaultdict
import torch

import contract as io
from runtime import copy


def structure(item,fn):
    if item is None:
        return None
    if isinstance(item,torch.Tensor):
        return fn(item)
    if isinstance(item,tuple):
        xs=tuple(structure(z,fn) for z in item)
        return xs if type(item) is tuple else type(item)(*xs)
    raise TypeError("Only tensors, tuples and empty outputs are transferable")


class Layout:
    """Flatten each dtype separately, preserving every bit, including signed zero."""
    def __init__(self,sample):
        self.sizes=defaultdict(int)
        self.shapes=[]
        def measure(x):
            label=(x.device,x.dtype)
            self.shapes.append((label,self.sizes[label],x.shape,x.numel()))
            self.sizes[label]+=x.numel()
        structure(sample,measure)
        self.template=sample

    def pack(self,sample):
        bins=defaultdict(list)
        iterator=iter(self.shapes)
        def add(x):
            label,_,shape,_=next(iterator)
            if x.shape!=shape or label!=(x.device,x.dtype):
                raise ValueError("A state tensor changed shape, device or dtype")
            bins[label].append(x.reshape(-1))
        structure(sample,add)
        assert next(iterator,None) is None
        return tuple(torch.cat(bins[key]) for key in self.sizes)

    def unpack(self,values):
        mapped=dict(zip(self.sizes,values,strict=True))
        iterator=iter(self.shapes)
        def slice_value(_):
            label,offset,shape,length=next(iterator)
            return mapped[label].narrow(0,offset,length).view(shape)
        return structure(self.template,slice_value)


class Blocks:
    def __init__(self,step,stamp):
        self.step=step
        self.stamp=stamp
        self.graph=None
        self.blocked=False
        self.audit=[]

    def capture(self,net,obs,state,body):
        self.net=net
        self.obs=io.detach(obs,True)
        self.layout=Layout((state,body))
        self.inputs=self.layout.pack((state,body))
        self.live,self.body=self.layout.unpack(self.inputs)
        self.previous=None

        def run():
            a,b,*outputs=self.step(net,self.obs,self.live,self.body)
            if self.other is None:
                self.other=Layout(tuple(outputs))
            return self.layout.pack((a,b)),self.other.pack(tuple(outputs))

        self.other=None
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.buffers=run()
        self.graph=graph

    def __call__(self,net,obs,state,body,tick):
        if tick==0:
            self.audit.append(dict(compared=0,mismatch=None,replayed=0))
        if self.blocked:
            return self.step(net,obs,state,body)
        if self.graph is None:
            self.capture(net,obs,state,body)
        assert self.net is net
        copy(self.obs,obs)
        if self.previous is None or state is not self.previous[0] or body is not self.previous[1]:
            copy((self.live,self.body),(state,body))
        else:
            # These buffers back the caller's unpacked tensors. The caller may
            # change numerical inputs between visits. Never replay such a state.
            copy(self.inputs,self.previous[2])
        self.graph.replay()
        data=tuple(q.clone() for q in self.buffers[0])
        other=tuple(q.clone() for q in self.buffers[1])
        a,b=self.layout.unpack(data)
        self.previous=(a,b,data)
        result=(a,b,*self.other.unpack(other))
        row=self.audit[-1]
        if tick<10:
            original=self.step(net,obs,state,body)
            row["compared"]+=1
            if self.stamp(original)!=self.stamp(result):
                self.blocked=True
                row["mismatch"]=tick
                return original
        row["replayed"]+=1
        return result
