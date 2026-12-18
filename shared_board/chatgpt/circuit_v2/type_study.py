"""95 actual key effects on the original six-tick ECHO surface in two pages."""
import numpy as np
import hashlib
import torch
import echo_world as echo
from fit_scriber import indices
from scriber import brightness


LESSONS=("none","learn","erased","sham","stale","shuffled","partial")


def content(pad,origin,style,arm,n):
    task=echo.make(pad,origin,style,arm,n)
    r=np.random.default_rng(origin)
    cards=np.stack([r.permutation(95) for _ in range(n)])
    return task._replace(copies=torch.as_tensor(cards,device=pad.device))


def sheets(task):
    # The card tray has 64 slots. Nothing is delivered from the unused
    # slots on the second page. The hand and all internal charges carry.
    return task._replace(copies=task.copies[:,:64]),task._replace(copies=torch.nn.functional.pad(task.copies[:,64:],(0,33)))


def run(bench,task):
    first,second=sheets(task)
    prior,a=bench.run(first,count=64)
    final,b=bench.run(second,prior,count=31)
    return final,torch.cat((a,b),1)


def examine(net,pad,task,after,tape):
    q=echo.Feedback(*tape.unbind(-1))
    n=len(task.style)
    lines=q.code.reshape(n,95,6)
    count=q.down.reshape(n,95,6).sum(-1)
    presses=lines.amax(-1)
    trial=(presses==task.copies)&(count==1)
    error=(q.invalid|q.wrong|q.held|q.misorder|q.moved).bool()
    # Only the examiner knows which image the simulator should have
    # printed for a given physical key. Compute this *after* every tick.
    order=indices(pad)
    shown=torch.where(task.rewire[:,None],(order[None]+7)%95,order[None])
    ink=pad.atlas[task.style[:,None],shown]
    gain=task.gain[:,None,None,None]
    light=(1.-gain)*.5+ink*gain
    wanted=net.compress(brightness(light.reshape(-1,128))).reshape(n,95,8)
    expected=torch.where((task.mark&~task.delay)[:,None,None],wanted,0.)
    observed=torch.cat((after.live.recent.reshape(n,64,8),after.live.extra_ink),1)
    difference=(observed-expected).abs().amax(2)
    stored=difference<=1.e-5
    correct=trial.all(1)&~error.any(1)&stored.all(1)
    data=dict(n=n,cards=n*95,typed=int(trial.sum()),down=int(q.down.sum()),wrong=int(q.wrong.sum()),
           invalid=int(q.invalid.sum()),held=int(q.held.sum()),misorder=int(q.misorder.sum()),
           moved=int(q.moved.sum()),stored=int(stored.sum()),active=int((observed.amax(2)>0).sum()),
           maximum=float(difference.max()),complete=int(correct.sum()),passed=bool(correct.all()),
           letters=hashlib.sha256(task.copies.cpu().numpy().tobytes()).hexdigest(),
           events=hashlib.sha256(tape.cpu().numpy().tobytes()).hexdigest(),
           memory=hashlib.sha256(observed.cpu().numpy().tobytes()).hexdigest())
    return data


def altered_pad(pad,face):
    """Exchange only lowercase effects in the classroom. Preserve the practice keyboard."""
    from copy import copy
    visible=copy(pad)
    visible.atlas=pad.atlas.clone()
    start=ord("a")-32
    stop=start+26
    visible.atlas[face,start:stop]=pad.atlas[face,start:stop].roll(-9,0)
    return visible


def study(net,pad,origin,face,lesson,n,bench):
    if lesson=="none":
        return None,None,bench
    assert face in (2,3,4,5)
    if lesson=="partial":
        pad=altered_pad(pad,face) if bench is None else bench.pad
    task=content(pad,17732027+origin,face,lesson,n)
    if bench is None:
        bench=echo.Bench(net,pad,sheets(task)[0])
    last,tape=run(bench,task)
    record=examine(net,pad,task,last,tape)
    if lesson=="erased":
        z=last.live
        last=last._replace(live=z._replace(recent=z.recent*0.,extra_ink=z.extra_ink*0.))
    return last,record,bench
