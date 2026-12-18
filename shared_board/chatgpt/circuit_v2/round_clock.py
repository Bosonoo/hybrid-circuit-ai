"""Time the unmodified graph, then compare it to an independent eager pass.

Only transfers during the unmeasured verification may overlap. Each return
is synchronised before CPU inspection. No desktop or device input.
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import checkpoint as ck
import device_clock as gpu
from fit_mature import parent_check
from interleave import transform
from runtime import tensors
from tensor_clock import motion,vary
import wall_clock as wall


def fetch(*values):
    out=[]
    for v in values:
        stage=gpu.pinned(v)
        gpu.upload(stage,v)
        out.append(stage)
    torch.cuda.current_stream().synchronize()
    return tuple(out)


def send(v):
    return transform(v,lambda t:t.to("cuda",non_blocking=True).contiguous())


class Reference(gpu.Eager):
    def __call__(self,obs,st):
        return fetch(*self.net(send(obs),send(st)))

    def tick(self,obs,st):
        return fetch(*self.net.tick(send(obs),send(st)))


def batch(net,replay):
    def audit(obs,st):
        # All CPU tensors in this route are snapshots from the caller.
        # The live graph only receives that route's own previous state.
        gpu.upload(replay.live,st)
        c,v,future=replay(obs,replay.live)
        return c,*fetch(v,future)
    return Reference(net),audit


def compare(a,b):
    for x,y in zip(tensors(a),tensors(b),strict=True):
        assert x.dtype==y.dtype and x.shape==y.shape
        assert x.contiguous().numpy().tobytes()==y.contiguous().numpy().tobytes()


def audit_copy(net,replay,frame,folder):
    plain=gpu.Eager(net)
    quick,read=batch(net,replay)
    a=plain.initial(1)
    b=quick.initial(1)
    c=plain.initial(1)
    d=quick.initial(1)
    for _ in range(10):
        one=plain(frame,a)
        two=quick(frame,b)
        compare(one,two)
        a=one[1]
        b=two[1]
        reference=replay.inspect(frame,c)
        actual=read(frame,d)
        compare(reference,actual)
        c=reference[2]
        d=actual[2]
    ck.record(folder/"transfer_check.json",dict(ticks=10,byte_equal=True,
            shape=list(frame.pixels.shape),reference=True,accelerated=True))


def verify_small(net,step,folder,opt):
    w=gpu.world
    p=w.make(761111,[w.EMPTY],"cpu","dev")
    frame=w.picture(p,p.kind,gpu.io.rest(p.start))
    audit_copy(net,step,frame,folder)
    reference,read=batch(net,step)
    checks=dict(motor=motion(reference,read,opt.seed,opt.ticks,folder,compare=True))
    for origin in (12310123,12330127):
        checks[str(origin)]=vary(reference,read,origin)
    ck.record(folder/"validation.json",checks)
    print("verified",net.core.seed,checks,flush=True)
    return all(q["passed"] for q in checks.values())


def verify_large(folder,net,step,samples,n,timed):
    warm=samples[0]
    s=wall.pages.initial(gpu.Eager(net),warm.surfaces[0])._replace(body=gpu.io.rest(warm.start))
    frame=warm.pad.observe(warm.surfaces[0],s)[0]
    audit_copy(net,step,frame,folder)
    return wall.validate(folder,net,step,samples,n,timed,reference=batch)


@torch.no_grad()
def run(a):
    pending=[]
    if a.test in ("small","both"):
        for seed in (1,2,3):
            pt=f"v2roundtrip{seed}/u001000.pt"
            proof=parent_check(pt,"roundtrip.json")
            assert proof["seed"]==seed and proof["neutral"]==0.
            params=SimpleNamespace(ticks=3000,seed=14210977,name=a.name+str(seed),
                  load="isolated",checkpoint=pt,verify=True,pace=False)
            pending.append((verify_small,gpu.run(params,True)))
    if a.test in ("large","both"):
        name=a.large_name if a.test=="both" else a.name
        assert name and (a.test!="both" or a.name!=name)
        for seed in (1,2,3):
            large=wall.setup(name,"v2roundtrip",seed,False,"isolated",family="roundtrip")
            pending.append((verify_large,large))
    print("Timing complete. Starting unmeasured comparison.",flush=True)
    verdict=[method(*args) for method,args in pending]
    if not all(verdict):
        raise ArithmeticError(("graph validation",verdict))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--test",required=True,choices=("small","large","both"))
    p.add_argument("--large-name",help="Separate prefix for the large timings in a combined test")
    p.add_argument("--name",required=True)
    run(p.parse_args())
