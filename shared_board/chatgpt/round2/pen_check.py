"""D1 structural checks, with no parameter update or benchmark predictions."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, load_json, Codec, words
from pulse import count
from studio import Studio, StudioStream, TAPS
from pen_lesson import PHRASES, RESERVED, KINDS, sentence, curves, SEGMENTS, reserved
from pen_practice import Demonstrations, losses
from train import setup
from ch3world import referee, subset, replace_rows, capture, scored, record


def close(x,y):
    torch.testing.assert_close(x,y,atol=.002,rtol=.001)


def network(d):
    c = Codec(d)
    ds = Demonstrations(d,c,"cpu")
    active, total = [], []
    (q,rgb,origin,axes,pos,reply),(move,velocity,pen) = ds.draw(2,16)
    index = torch.tensor([0,1,3,6,50,57,66,79])
    x = tuple(x[index] for x in (q,rgb,origin,axes,pos,reply))
    y = tuple(x[index] for x in (move,velocity,pen))
    assert not set(PHRASES).intersection(RESERVED)
    for k in range(7):
        assert all(len(words(sentence(s,k)))<=16 for s in RESERVED)
    assert bool(reserved(0.))
    assert torch.count_nonzero(x[1][:5])==0
    for a in "CG":
        model = Studio(a,c,2,False)
        active.append(count(model))
        total.append(sum(z.numel() for z in model.parameters()))
        full = model(*x)
        loss = losses(full,y)
        loss.sum().backward()
        for key,p in model.named_parameters():
            assert key.startswith("ink.")==p.requires_grad
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(),key
        with torch.inference_mode():
            stream = StudioStream(model,c)
            st = model.start(len(index))
            frame = x[1]
            for q0 in x[0].split(1,1):
                turn, eye = model.listen_once(q0,st,frame,stream.fixed,stream.command_fixed,
                                               stream.ink_fixed,x[2:4])
                st = turn.state
            both = torch.tensor([3,6,0])
            zero = model.start(len(index))
            st2 = replace_rows(zero,both,subset(st,both))
            for left,right in zip(subset(st,both),subset(st2,both)):
                assert left.equal(right)
            for i in range(TAPS):
                m,v,p,st = stream.advance(x[4][:,i],st,frame)
                for u,ref in zip((m,v,p),full[:3]):
                    close(u,ref[:,i])
            assert (st.pulse[:,-1]==1.).all() and (st.pulse.sum(-1)==1.).all()
            lp = model.logprob(turn,x[-1],stream.fixed)
            mask = x[-1][...,0].ne(0)
            close(-(lp*mask).sum()/mask.sum(),full[-1])
            # On a zero plan link the old hand must be identical.
            r,s,w = model.hand.step(eye,x[4],None,stream.motor_fixed)
            p0 = model.ink.drive(model.hand,eye,st.program,st.link*0,st.origin,st.axes,x[4])
            close(r,p0[0])
            close(s,p0[1])
            close(w,p0[3])
    print("No updates. Trainable, total",active,total)
    assert all(abs(x[0]/x[1]-1.)<.01 for x in (active,total))


def grader():
    h = referee()
    rng = np.random.default_rng(101)
    for i,k in enumerate(KINDS):
        w = h.PlainWorld(rng)
        w.kind = k
        size = h.SIZES[k][1]
        pts = h.plain_shape(k,size,0.,1.)
        w.guide = h.vd.Path_(pts+64.-pts[:1])
        w.wish = (i,size,0.,1.)
        w.pos = w.guide.start.copy()
        w.phase = "approach"
        item = record(w,0)
        path = curves()[i]*size+64.
        assert np.linalg.norm(path-w.guide.at(np.linspace(0,w.guide.L,SEGMENTS+1)),axis=1).max()<.16
        for t,loc in enumerate(path):
            before = w.pos.copy()
            w.step(True,loc-w.pos,True,practice=False)
            capture(item,w,before,t)
        w.step(False,np.zeros(2),False,practice=False)
        capture(item,w,w.pos,t+1)
        result = scored(h,item)
        assert result["started"] and result["made"] and result["finished"] and result["coverage"]==1.,k
    print("Demonstration and CH3 metric conventions agree")


if __name__=="__main__":
    setup("cpu")
    network(load_json(WORK/"practice.json"))
    grader()
