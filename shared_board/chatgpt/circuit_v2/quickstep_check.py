"""QUICKSTEP. Reproduce each full update before timing the replacement."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
from pathlib import Path
import time
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quickstep as run
import worldschool_clock as clock
from worldschool_clock import w


def verify(h):
    assert sys.flags.isolated and not sys.flags.optimize
    begin=time.monotonic()
    folder=h/"v2worldschool"
    record=folder/"quickstep.json"
    assert not record.exists()
    seat=h/"v2seafoldcourse1"
    book=w.prepare(seat,"cuda")
    assert book["weights"]==w.PARENTS[0]
    early=w.read(folder/"time12.json")
    assert early["parent"]==w.PARENTS[0]
    x,y=w.stream(seat,"aligned","cuda")
    x=F.pad(x[:8,:12].contiguous(),(0,32))
    y=F.pad(y[:8,:12].contiguous(),(0,32),value=-100)
    baseline=None
    evidence=[]
    screen=[]
    full=[]
    for mode,steps in ((False,3),(True,8),(True,3)):
        run.enable(mode)
        net=w.build(seat,book,"cuda",False).requires_grad_(False)
        part=w.select(net).requires_grad_(True)
        rest=w.flat(net,part)
        opt=torch.optim.Adam(part.parameters(),lr=.0001,foreach=False)
        s=net.initial(12)
        screen.append(clock.guard(h))
        measurements=[]
        torch.cuda.reset_peak_memory_stats()
        for j in range(steps):
            step,seconds,s=clock.tick(net,part,opt,x[j],y[j],s,j+1)
            with torch.no_grad():
                pred,hidden=net(x[j],s)
                read=w.stamp([run_hash(z)for group in hidden for z in group]+[run_hash(pred)])
            grad=w.stamp([run_hash(p.grad)for p in part.parameters() if p.grad is not None])
            if j<3:
                assert step==early["updates"][j]
                if baseline is not None:
                    assert baseline[j]["gradient"]==grad and baseline[j]["current"]==read
            measurements.append(dict(**step,gradient=grad,current=read,seconds=seconds))
        screen.append(clock.guard(h))
        if baseline is None:baseline=measurements
        assert w.flat(net,part)==rest
        full.append(dict(accelerated=int(mode),count=steps,ticks=measurements,
                         peak=torch.cuda.max_memory_allocated(),last=w.flat(part)))
        del net,opt,part,s,pred,hidden
    assert full[0]["last"]==full[-1]["last"]
    proof=dict(parent=w.PARENTS[0],params=w.AMOUNT,active=w.CHANGE,rows=12,span=256,
               programs={n:w.digest(Path(__file__).with_name(n+".py"))
                          for n in ("worldschool_clock","quickstep","quickstep_check")},
               history=w.digest(folder/"time12.json"),steps=full,temperatures=screen,
               duration=time.monotonic()-begin)
    w.write(record,proof)
    print("Verified",w.digest(record),[round(t["seconds"],4)for t in full[1]["ticks"]],
          screen,round(proof["duration"],3))


def run_hash(x):
    import hashlib
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


if __name__=="__main__":
    verify(Path(sys.argv[1]))
