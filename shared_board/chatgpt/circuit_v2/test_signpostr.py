"""Disjoint cards, counterbalanced trace, exact match to training and frozen controls."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from signpostr_world import select,both_decks,held_material,Contrast
from signpostr_train import build,SEAL,KINDS,signature
from signpostr_run import paths
from signpost_train import count,sample,build as baseline,raw_weights
from signpost_cell import State
from signpost_world import frame,material,PANEL,FEEDBACK,CAP,BATCH,make


class Contact:
    def mix(self,x):
        return x

    def go(self,x):
        return x.new_full((len(x),1),40.)

    def hand(self,x):
        a=x.new_zeros(len(x),3)
        a[:,-1]=20.
        return a


class Revision(unittest.TestCase):
    def test_new(self):
        assert signature(both_decks())==SEAL
        prior=material()
        data=held_material()
        blocked={z.tobytes() for items in prior for z in items.reshape(-1,25)}
        assert np.array_equal(prior[0],data[0])
        assert not any(z.tobytes() in blocked for images in data[1:] for z in images.reshape(-1,25))
        for k in PANEL:
            assert np.array_equal(select(k,"old")[3],make(k)[3])
            xx,_,_,target,_=select(k,"new")
            assert len(xx)==256 and (target[::2]!=target[1::2]).all()
        paths0=[paths(Path(),"signed",1,"single",split,arm)
                for split in ("old","new") for arm in ("original","contrast")]
        assert len(set(paths0))==4 and paths0[0].parent!=paths0[1].parent

    def test_course(self):
        for i in (1,2,3):
            sample0,y,digest=sample(material()[0],i,900)
            picked,mark,options=sample0
            both=(options[:5]==picked[:,:,None,:]).all(-1)
            assert (both.sum(-1)==1).all()
            selected=both.long().argmax(-1)
            correct=torch.cat((y[:4],1-y[4:5]))
            flash=FEEDBACK[(selected==correct).numpy().astype(int)].reshape(5,BATCH,-1)
            assert np.array_equal(mark.numpy(),flash)
            for method in KINDS:
                a=build(method,i)
                b=baseline(method,i)
                assert raw_weights(a)==raw_weights(b) and count(a)==8608
                tested=a.examples(*sample0)
                assert torch.allclose(tested,a.examples(picked,mark,options.flip(2)).flip(2),
                                      atol=1.e-6,rtol=0.)
                torch.nn.functional.cross_entropy(tested.flatten(0,1),y.flatten()).backward()
                assert all(u.grad is not None and u.grad.abs().sum()>0 and torch.isfinite(u.grad).all()
                           for u in a.parameters())

    @torch.inference_mode()
    def test_anti(self):
        x,cards,*_=select("single","new")
        tiles,point,answers=cards[0]
        n=len(x)
        image=frame(x,np.zeros(n,bool),tiles,point,np.ones(n,bool))
        for mode in KINDS:
            act=build(mode,2)
            s=act.initial(n)
            traces=[]
            for side in (0,1):
                hold=s.held.clone()
                hold[:,side]=1.
                cmd,r,pre,_=act.tick(Contact(),image,State(s.memory,s.eligibility,hold))
                assert (cmd[:,2]>.65).all()
                assert torch.equal(s.memory,r.memory)
                assert torch.equal(r.held,hold)
                assert r.eligibility.abs().max()<=1. and r.eligibility.abs().sum()>0
                traces.append(r.eligibility)
            assert torch.equal(traces[0],-traces[1])
            assert torch.equal(traces[0][::2],traces[0][1::2])

    @torch.inference_mode()
    def test_each_mark(self):
        picked,flashes,query=sample(material()[0],2,739)[0]
        hand=Contact()
        for kind in KINDS:
            net=build(kind,1)
            direct=net.examples(picked,flashes,query)
            xy=np.tile([14,29],(BATCH,1))
            loc=np.tile([[14,29],[41,24]],(BATCH,1,1))
            down=np.zeros(BATCH,bool)
            state=net.initial(BATCH)
            for j in range(5):
                left=picked[j]
                right=query[j].sum(1)-left
                cards=torch.stack((left,right),1).numpy().astype(np.uint8)
                board=frame(xy,down,cards,loc,np.ones(BATCH,bool))
                held=state.held.clone()
                held[:,0]=1.
                _,s,_,_=net.tick(hand,board,State(state.memory,state.eligibility,held))
                _,s,_,_=net.tick(hand,frame(xy,~down),s)
                mark=flashes[j].numpy().reshape(BATCH,5,3).astype(np.uint8)
                _,state,_,_=net.tick(hand,frame(xy,down,flash=mark),s)
                for k in ((3,4) if j==3 else (j,) if j<3 else (5,)):
                    prediction=net.logits(net.encode(query[k]),state.memory)
                    torch.testing.assert_close(prediction,direct[k],atol=2.e-6,rtol=1.e-5)


if __name__=="__main__":
    unittest.main()
