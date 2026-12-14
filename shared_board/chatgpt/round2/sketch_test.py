"""D1R primary, repeated D1 and ideal-plan *control* assessments. No fitting."""
import argparse
from pathlib import Path
import sys
import hashlib

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sketch import Sketch, StudioStream, load_sketch
from sketch_fit import Teach, losses
from train import setup, clock
from pulse import count
from lessons import WORK, Codec, load_json, save_json, words
import ch3world as bench
from pen_test import score
from pen_lesson import PHRASES, KINDS, WAIT, T, SEGMENTS, EXTRA, plane, sentence

NEW = ("Please draw me {a} {v}.","Paint {a} {v} for me now.","Will you draw the {v} for me?",
       "I would like {a} {v}, please draw it.","Sketch {a} {v} for me.","Could you please make {a} {v}?")


def check(d):
    c = Codec(d)
    ds = Teach(d,c,"cpu")
    h = hashlib.blake2b(digest_size=12)
    x = ds.batch(131,2,h)
    seen = set(q for q,a,_ in d["ordinary"])
    seen |= {sentence(q,i) for i in range(7) for q in PHRASES}
    held = {sentence(q,i) for i in range(7) for q in NEW+bench.RESERVED}
    assert not seen.intersection(held) and len(held)==84 and max(len(words(q)) for q in held)<=16
    tracked = []
    for arm in "CG":
        net = Sketch(arm,c,1)
        loss = losses(net,x)
        loss.sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters() if p.requires_grad)
        tracked.append([count(net),sum(p.numel() for p in net.parameters())])
        with torch.inference_mode():
            stream = StudioStream(net,c)
            before = net.start(4)
            prompts = ["Hello there."]*4
            turn,eye = stream.observe(prompts,before)
            st = turn.state
            # Old movement must be unchanged when the new signal is disconnected.
            pos = torch.rand(4,2)*120.
            off = st._replace(link=st.link*0.)
            m,v,p,_ = stream.advance(pos,off)
            r,s,_ = net.hand.step(eye,pos[:,None],off.motion,stream.motor_fixed)
            torch.testing.assert_close(m,r[:,0])
            torch.testing.assert_close(v,s[:,0])
            # Every hand stays bit-identical to its J1R starting point.
            w = torch.load(WORK/f"J1R_joint_{arm}1.pt",weights_only=True,map_location="cpu")
            assert all(torch.equal(net.state_dict()[k],v) for k,v in w["model"].items())
    assert all(abs(i/j-1.)<.01 for i,j in zip(*tracked))
    print("No overlap. New and total counts",tracked)


@torch.inference_mode()
def perfect(h,name,c,device):
    """Supply CH3's ideal check points to the tested motor. Never counted as a learned result."""
    seed = int(name[1])
    rng = np.random.default_rng([32855,seed])
    kinds = np.repeat(KINDS,64)
    n = len(kinds)
    worlds = [h.PlainWorld(np.random.default_rng([seed,811,i])) for i in range(n)]
    items,origin,axes,points = [],[],[],[]
    for w,k in zip(worlds,kinds):
        w.kind = str(k)
        w.guide,w.wish = h.place_plain(rng,w.kind)
        _,size,a,sign = w.wish
        w.phase,w.react = "approach",0
        items.append(bench.record(w,0))
        origin.append(w.guide.start+rng.normal(0.,h.OFF_SD,size=2))
        basis = plane(np.array([size]),np.array([a]),np.array([sign]))[0]
        axes.append(basis)
        curve = w.guide.at(np.linspace(0,w.guide.L,1+SEGMENTS))
        points.append((curve-w.guide.start)@np.linalg.inv(basis))
    obs = lambda x:torch.as_tensor(np.array(x),device=device,dtype=torch.float32)
    path = obs(np.pad(points,((0,0),(WAIT,EXTRA),(0,0)),mode="edge"))
    net,meta = load_sketch(name,c,device)
    a = StudioStream(net,c)
    st = net.start(n)
    # The real aim *alone* is being intervened on, with full route,
    # prescribed pen times and the same geometry as the model.
    active = torch.arange(T,device=device)<T-EXTRA
    down = active & (torch.arange(T,device=device)>=WAIT)
    st.program[:,:,:2].copy_(path)
    st.program[:,:,2:4].copy_((2.*active-1.)[:,None])
    st.program[:,:,4].copy_(2.*down-1.)
    st.pulse[:,0] = 1.
    st.link.fill_(1.)
    st = st._replace(origin=obs(origin),axes=obs(axes))
    ended = np.zeros(n,bool)
    for t in range(401):
        pos = obs([w.pos for w in worlds])
        m,v,z,st = a.advance(pos,st)
        values = torch.cat((m[:,None],z[:,None],v),-1).double().cpu().numpy()
        for i in np.flatnonzero(~ended):
            w = worlds[i]
            before = w.pos.copy()
            w.step(bool(values[i,0]>0),values[i,2:],bool(values[i,1]>0),practice=False)
            bench.capture(items[i],w,before,t)
            ended[i] = w.event in ("gone","missed")
        if ended.all():
            break
    result = bench.measure([bench.scored(h,item) for item in items])
    save_json(WORK/f"D1R_{name}_control_result.json",dict(name=name,control=result,ended=clock()))


def same_model(name,c,device,prefix):
    return load_sketch(name,c,device)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--stage",choices=["bench","retention","language","check"],default="bench")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    if args.stage=="check":
        check(d)
    else:
        h = bench.referee() if args.stage=="bench" else None
        for name in args.names:
            score(name,d,p,args.stage,args.device,h,"D1R",same_model,templates=NEW,bench_seed=71)
            if args.stage=="bench":
                score(name,d,p,args.stage,args.device,h,"D1Ro",same_model)
                perfect(h,name,Codec(d),args.device)
                print(clock(),name,"complete",flush=True)
