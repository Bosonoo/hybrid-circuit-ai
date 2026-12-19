"""Count capture, staging and synchronised CPU commands for one simulator tick.

The host transfers are captured only for pinned buffers at stable addresses.
Circuit state is retained exactly as for the ordinary CUDA replay.
"""
from time import perf_counter
import torch
import device_clock as d
import round_clock as checks


class Pinned(d.Replay):
    def __init__(self,net,obs):
        start=perf_counter()
        super().__init__(net,obs)
        d.copy(self.staging,obs)
        assert all(t.is_pinned() for t in d.tensors((self.staging,self.destination,self.healthy)) if t.numel())
        # The initial graph established the output schema. Capture with the
        # same model weights, input buffers and health condition.
        graph=torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph,stream=self.stream):
            d.upload(self.ready,self.staging)
            command,voltage=self.advance()
            d.upload(self.destination,command)
            self.healthy.copy_(self.finite,non_blocking=True)
        torch.cuda.synchronize()
        self.graph=graph
        self.cmd,self.voltage=command,voltage
        self.meta.update(mode="pinned",setup=perf_counter()-start)

    def __call__(self,obs,state):
        if state is not self.live:
            d.copy(self.live,state)
        d.copy(self.staging,obs)
        self.graph.replay()
        torch.cuda.current_stream().synchronize()
        if not self.healthy.item():
            raise FloatingPointError("non-finite command, output or circuit state")
        return d.io.detach(self.destination,True),self.voltage,self.live


def bytes_of(tensor):
    flat=tensor.contiguous().reshape(-1)
    if flat.stride(0)!=1:
        flat=flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def bits(a,b):
    """Compare tensor payloads as bytes. Negative zero counts as a difference."""
    flags=[]
    for x,y in zip(d.tensors(a),d.tensors(b),strict=True):
        assert x.device==y.device and x.shape==y.shape and x.dtype==y.dtype
        flags.append((bytes_of(x)==bytes_of(y)).all())
    return torch.stack(flags)


class Pair:
    """Run both unbatched graphs on the same CPU observation, off the clock."""
    def __init__(self,baseline,test):
        self.baseline=baseline
        self.test=test
        self.rows=0
        self.count=0

    def __call__(self,obs,live):
        previous=self.test.live if live is self.baseline.live else live
        before=d.io.detach(obs,True)
        a=self.baseline(obs,live)
        b=self.test(obs,previous)
        checks.compare(before,obs)
        checks.compare(before,self.test.staging)
        checks.compare(before,self.baseline.staging)
        checks.compare(a[0],b[0])
        left=self.baseline
        right=self.test
        flags=bits((left.ready,left.cmd,left.finite,a[1:]),(right.ready,right.cmd,right.finite,b[1:]))
        if not bool(flags.all().item()):
            raise AssertionError((self.rows,"tensor mismatches",(~flags).nonzero().flatten().tolist()))
        self.rows+=1
        self.count+=flags.numel()
        return a


class Tape:
    def __init__(self,step):
        self.step=step
        self.commands=[]

    def __call__(self,obs,st):
        y=self.step(obs,st)
        # Command already detached by both policies. No state read on the
        # timed path other than the synchronised proposal and health check.
        self.commands.append(y[0])
        self.last=y[2]
        return y
