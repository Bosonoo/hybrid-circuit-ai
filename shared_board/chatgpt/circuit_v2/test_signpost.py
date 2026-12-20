"""SIGNPOST. No secret labels on the visible path."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from signpost_world import (material,make,stamp,lock,generate,BATCH,frame,advance,
    FEEDBACK,PATTERN,score_position)
from signpost_cell import Stamp,State,see,KINDS
from signpost_train import build,signature,LOCK,count,raw_weights,sample
from signpost_run import arrange,rewrite,proof
from compass_cell import Pathway


class TestSignpost(unittest.TestCase):
    def test_deck(self):
        assert signature(lock())==LOCK
        for name in ("single","twins","crowd","reverse"):
            start,cards,pos,y,r=make(name)
            assert np.array_equal(1-y[::2],y[1::2])
            assert np.array_equal(r[::2],r[1::2])
            for tiles,layout,answer in cards:
                assert np.array_equal(layout[::2],layout[1::2])
                assert np.array_equal(tiles[::2],tiles[1::2])
            assert ((cards[0][1]!=pos).any(-1)).all()
            assert np.array_equal(arrange(cards[0][0],r),arrange(cards[0][0],r^1)[:,::-1])

    def test_retina(self):
        x,cards,_,_,_=make("single")
        art,at,truth=cards[0]
        down=np.arange(len(x))%2==1
        rgb=frame(x,down,art,at,np.ones(len(x),bool))
        p,l,seen,pts,strength,g,q=see(rgb)
        assert np.array_equal(art,p.numpy()) and np.array_equal(at,l.numpy())
        assert seen.all() and np.array_equal(pts.numpy(),x) and not g.any()
        assert torch.equal(q[0],torch.from_numpy(PATTERN["?"].reshape(-1)).float()/255.)
        assert np.allclose(strength.numpy(),np.where(down,160/255.,1.))
        assert np.array_equal(see(frame(x,down,flash=FEEDBACK[truth]))[5].numpy(),FEEDBACK[truth].reshape(-1,15))

    def test_matched(self):
        a,b=(build(k,1) for k in KINDS)
        assert raw_weights(a)==raw_weights(b) and count(a)==count(b)==8608
        inputs,target,stamp0=sample(material()[0],1,1)
        picked,marks,probes=inputs
        assert marks.shape==(5,BATCH,15)
        assert target.shape==(6,BATCH) and probes.shape==(6,BATCH,2,25)
        e=b.encode(picked[0])
        m=torch.rand_like(e)-.5
        assert torch.allclose(b.update(m,e,marks[0]),b.gates(torch.cat([e,marks[0]],1),m),
                              atol=1.e-6,rtol=0)
        assert torch.equal(a.update(m,e*0,marks[0]),m)
        assert a.update(m,e,marks[0]).abs().max()<=1.
        for net in (a,b):
            loss=torch.nn.functional.cross_entropy(net.examples(*inputs).reshape(-1,2),target.ravel())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                       for p in net.parameters())

    @torch.inference_mode()
    def test_sides(self):
        x,cards,_,_,_=make("single")
        tiles,sites,truth=cards[0]
        n=len(x)
        rgb=frame(x,np.zeros(n,bool),tiles,sites,np.ones(n,bool))
        hand=Pathway().eval()
        for k in KINDS:
            act=build(k,1)
            s=act.initial(n)
            cmd,after,a,q=act.tick(hand,rgb,s)
            assert np.array_equal(rgb[::2],rgb[1::2])
            assert torch.equal(cmd[::2],cmd[1::2]) and q.eq(0).all()
            assert torch.equal(after.held[:,0],torch.ones(n))
            twin=State(s.memory,act.encode(torch.from_numpy(tiles[:,0]).float()),s.held)
            markers=frame(x,np.zeros(n,bool),flash=FEEDBACK[truth])
            quiet,z,r,_=act.tick(hand,markers,twin)
            assert not quiet.any() and not z.eligibility.any()
            assert torch.equal(z.memory,act.update(twin.memory,twin.eligibility,
                       torch.from_numpy(FEEDBACK[truth].reshape(-1,15)).float()))
            assert proof(z)==proof(rewrite(z,"restart"))==proof(rewrite(z,"sham"))
            diff=rewrite(z,"exchange")
            assert torch.equal(diff.memory[::2],z.memory[1::2])
            assert torch.equal(diff.held,z.held) and torch.equal(diff.eligibility,z.eligibility)
            assert proof(z)==proof(act.tick(hand,frame(x,np.zeros(n,bool)),z)[1])

    def test_actuation(self):
        xy=np.array([[8,7],[60,3]])
        z=np.zeros(2,bool)
        loc,d=advance(xy,z,np.array([[1.,-1.,.66],[1.,0.,.64]]))
        assert loc.tolist()==[[14,1],[63,3]] and d.tolist()==[True,False]
        _,u=advance(loc,d,np.array([[0.,0.,.36],[0.,0.,0.]]))
        assert u.tolist()==[True,False]
        targets=np.array([[[16,1],[40,4]],[[3,6],[60,3]]])
        assert score_position(targets,loc).tolist()==[0,-1]


if __name__=="__main__":
    unittest.main()
