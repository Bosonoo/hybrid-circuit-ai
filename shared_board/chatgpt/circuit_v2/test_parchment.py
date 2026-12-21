"""Conservation, no new actions, mixture normalisation and restart tests."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parchment_cell import View,Readiness,transfer,confidence,FIELD,GAIN,STEPS
from parchment_fit import (config,plan,init,alter,update,old,signal,LOCK,sheets,LESSONS,
                            BATCH,UPDATES,KINDS,setup)
from wholeword_cell import signs


class Read(unittest.TestCase):
    def test_cases(self):
        drills,splits,key=sheets(Path.home()/"Documents/data/hybrid-circuit-v2")
        self.assertEqual(key,LOCK)
        self.assertEqual([len(x) for x in splits.values()],[16,16,32])
        self.assertEqual(len(drills),64)
        self.assertEqual(len({r["check"] for r in splits["fresh"]}),4)
        for i in (1,2,3):
            self.assertEqual(plan(i).shape,(512,32))

    def test_bounded(self):
        a=torch.randn(4096,4,generator=torch.Generator().manual_seed(224)).mul(2.).softmax(-1)
        p=(a[:,0]>=.65)|(a[:,3]>=.65)
        for c in (-100.,-2.,0.,2.,100.):
            q=transfer(a,torch.full((len(a),),c))
            self.assertTrue(torch.equal(q[~p],a[~p]))
            self.assertTrue(torch.equal(q[:,1:3],a[:,1:3]))
            self.assertTrue(bool((q>=0).all()))
            self.assertTrue(torch.allclose(q.sum(-1),a.sum(-1),atol=5.e-7,rtol=0.))
            if c==0:
                self.assertTrue(torch.equal(a,q))

    def test_signal(self):
        setup("cpu",399)
        letters=signs()
        p=torch.randn(2,STEPS,8,16)
        prior=torch.randn(2,8).log_softmax(-1)
        permitted=torch.rand(len(letters))>.6
        permitted[3]=True
        s=confidence(p,prior,letters,permitted)
        self.assertTrue(bool(s.isfinite().all()))
        pressure=torch.stack([((GAIN*p[:,:,k]@letters.T).softmax(-1)*prior[:,k,None,None].exp())
                                for k in range(8)]).sum(0)*permitted
        r=pressure/pressure.sum(-1,keepdim=True)
        alive=torch.cat([torch.ones((2,1)),(1.-r[:,:,3]).cumprod(1)[:,:-1]],1)
        peak=(r.max(-1).values*alive).sum(-1)/alive.sum(-1)
        torch.testing.assert_close(peak,s[:,0],rtol=1.e-5,atol=1.e-6)
        reversed_=confidence(p.flip(2),prior.flip(1),letters,permitted)
        torch.testing.assert_close(s,reversed_,rtol=1.e-5,atol=1.e-6)
        only=torch.zeros_like(permitted)
        only[3]=True
        strong=letters[801].expand_as(p)*1000.
        x=confidence(strong,prior,letters,only)
        torch.testing.assert_close(x[:,0],torch.ones(2))
        torch.testing.assert_close(x[:,6],torch.full((2,),1./STEPS))

    def test_training(self):
        setup("cpu",591)
        x=View(torch.randn(256,FIELD),torch.randn(256,4).softmax(-1),torch.rand(256,9))
        y=torch.randn(256)
        ix=torch.from_numpy(plan(1))
        for mode in KINDS:
            obj,opt=init(mode,1)
            self.assertEqual(old.count(obj),2665)
            a=alter(x,mode)
            self.assertEqual(bool(torch.equal(a.confidence,x.confidence)),mode!="shuffled")
            one=update(obj,opt,a,y,ix[0],1)
            two=update(obj,opt,a,y,ix[1],2)
            self.assertEqual(one["features"],0.)
            self.assertGreater(one["returning"],0.)
            self.assertEqual(two["signs"]==0.,mode=="context")
            matrix=View(*(q[:1] for q in x))
            restored=signal({k:v[0].tolist() for k,v in matrix._asdict().items()})
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(matrix,restored,strict=True)))


if __name__=="__main__":
    unittest.main()
