"""Batch-one simulated frame to CPU proposal through native CUDA replay.

Input staging and synchronous output transfer count in the time. No OS.
Only a fixed graph of one tick is replayed. Its in-place state buffer is
the complete, inspectable recurrence, including light and link history.
"""
from pathlib import Path
import sys
import time
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import contract as io
import assembly
import checkpoint as ck
from interleave import transform
from runtime import tensors,copy
from tensor_clock import body,motion,vary
from trainer import now
from visit_full import fp
import world


def upload(destination,source):
    for x,y in zip(tensors(destination),tensors(source),strict=True):
        x.copy_(y,non_blocking=True)


def pinned(v):
    return transform(v,lambda t:torch.empty(t.shape,dtype=t.dtype,device="cpu",pin_memory=True))


def cpu(v):
    return transform(v,lambda t:t.cpu())


def gpu(v):
    return transform(v,lambda t:t.to("cuda").contiguous())


def finite(command,voltage,live):
    fields=[x.reshape(-1) for x in tensors((command,voltage,live)) if x.is_floating_point()]
    return torch.isfinite(torch.cat(fields)).all()


class Eager:
    """Reference for trace comparison only. CPU simulator, eager CUDA model."""
    def __init__(self,net):
        self.net=net

    def initial(self,n):
        return cpu(self.net.initial(n))

    def __call__(self,obs,state):
        y,new=self.net(gpu(obs),gpu(state))
        return cpu(y),cpu(new)

    def tick(self,obs,state):
        y,new,packet=self.net.tick(gpu(obs),gpu(state))
        return cpu(y),cpu(new),cpu(packet)


class Replay:
    def __init__(self,net,obs):
        start=time.perf_counter()
        self.net=net
        self.ready=gpu(obs)
        self.staging=pinned(obs)
        # Clocked.initial shares the original sample with its charges.
        # Values agree at t=0, but an in-place replay must let them diverge.
        self.live=io.detach(net.initial(1),True)
        addresses=[x.data_ptr() for x in tensors(self.live) if x.numel()]
        assert len(addresses)==len(set(addresses))
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(6):
                self.advance()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.cmd,self.voltage=self.advance()
        self.destination=pinned(self.cmd)
        self.healthy=torch.empty((),dtype=torch.bool,device='cpu',pin_memory=True)
        torch.cuda.synchronize()
        self.meta=dict(setup=time.perf_counter()-start,n_inputs=len(list(tensors((obs,self.live)))),
                       n_state=len(list(tensors(self.live))),mode="cuda",messages={},
                       input_bytes=sum(x.element_size()*x.numel() for x in tensors(self.ready)),
                       state_bytes=sum(x.element_size()*x.numel() for x in tensors(self.live)),
                       health_bytes=1,command_bytes=sum(x.element_size()*x.numel() for x in tensors(self.cmd)))

    def advance(self):
        y,after=self.net(self.ready,self.live)
        command=io.propose(y,body(self.ready))
        copy(self.live,after)
        self.finite=finite(command,y,self.live)
        return command,y

    def __call__(self,obs,state):
        # Only the first invocation or an explicit restore replaces the state.
        # The returned live reference is valid through the next transition.
        if state is not self.live:
            copy(self.live,state)
        copy(self.staging,obs)
        upload(self.ready,self.staging)
        self.graph.replay()
        upload(self.destination,self.cmd)
        self.healthy.copy_(self.finite,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        if not self.healthy.item():
            raise FloatingPointError('non-finite command, output or circuit state')
        return io.detach(self.destination,True),self.voltage,self.live

    def inspect(self,obs,state):
        command,voltage,live=self(obs,state)
        return command,cpu(voltage),cpu(live)


@torch.no_grad()
def run(a,defer=False):
    assert a.ticks>0 and a.ticks%125==0
    net,d=assembly.load(a.checkpoint,"cuda")
    net.eval().requires_grad_(False)
    net.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),at=now(),
              seed=net.core.seed,ticks=a.ticks,trial_seed=a.seed,pace=a.pace,mode="cuda",load=a.load,
              verify=a.verify,device="cuda",usd=0,os_input=False,sources=ck.source()))
    warm=world.make(761111,[world.EMPTY],"cpu","dev")
    frame=world.picture(warm,warm.kind,io.rest(warm.start))
    step=Replay(net,frame)
    ck.record(folder/"build.json",step.meta)
    print("build",step.meta,flush=True)
    result=motion(net,step,a.seed,a.ticks,folder,a.pace)
    ck.record(folder/"timing.json",result)
    print(result,flush=True)
    if defer:
        assert a.verify and not a.pace
        return net,step,folder,a
    if a.verify:
        validate(net,step,folder,a)


@torch.no_grad()
def validate(net,step,folder,a):
    plain=Eager(net)
    checks=dict(motor=motion(plain,step.inspect,a.seed,a.ticks,folder,compare=True))
    print("motor",checks["motor"],flush=True)
    for origin in (12310123,12330127):
        checks[str(origin)]=vary(plain,step.inspect,origin)
        print(origin,checks[str(origin)],flush=True)
    ck.record(folder/"validation.json",checks)
    assert all(row["passed"] for row in checks.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--ticks",type=int,default=3000)
    parser.add_argument("--seed",type=int,default=14210977)
    parser.add_argument("--load",choices=("isolated","shared"),default="shared")
    parser.add_argument("--pace",action="store_true")
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args())
