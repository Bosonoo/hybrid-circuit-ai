"""Small controls for a branch that must not influence an old fact early."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
import defer_cell as c
import defer_after as da
import defer_world as w
import fit_defer as f
import thread_memory as t


def sample(n=4):
    bank=torch.zeros(n,t.ROWS,t.SITES,t.VOCAB)
    bank[:,0,0,3]=1.
    bank[:,0,1,4]=1.
    key=w.ready(bank)
    key[:,c.BASE:c.BASE+t.CONTACTS].zero_()
    key[:,c.BASE+8]=1.
    return key


def options(key,x,ok):
    onset=nn.Linear(c.z.FEATURES,t.ROWS*2)
    with torch.no_grad():
        onset.weight.zero_()
        onset.bias.zero_()
    return c.trial(key,F.one_hot(torch.tensor(x),65).float(),torch.tensor(ok),c.z.codebook(2),
                onset,torch.zeros(t.VOCAB))


class Window(unittest.TestCase):
    def test_nothing_commits_until_valid_boundary(self):
        key=sample()
        old=key.clone()
        x=[0,0,1,0]
        ok=[True,True,True,False]
        charges=options(key,x,ok)
        new,_,_=c.resolve(key,torch.tensor(ok),(torch.tensor(x)==0).float()[:,None],charges,
                       torch.tensor([[1.],[-1.],[1.],[1.]]),"late")
        self.assertTrue(torch.equal(key,old))
        self.assertEqual(new[0,8],1.)
        self.assertEqual(new[0,3],0.)
        self.assertTrue(torch.equal(new[1:,:t.CONTACTS],key[1:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS]))
        self.assertTrue(torch.equal(new[-1],key[-1,t.PREVIOUS:]))
        self.assertTrue(torch.equal(new[:2,:t.CONTACTS],new[:2,c.BASE-t.PREVIOUS:c.BASE-t.PREVIOUS+t.CONTACTS]))

    def test_opposite_late_evidence(self):
        key=sample(2)
        key[:,-1]=1.
        key[:,-2]=torch.tensor([1.,-1.])
        flags=torch.tensor([True,True])
        parts=options(key,[0,0],flags.tolist())
        prefix=key.new_ones(2,1)
        voltage=torch.tensor([[-1.],[1.]])
        a,_,_=c.resolve(key,flags,prefix,parts,voltage,"early")
        b,_,_=c.resolve(key,flags,prefix,parts,voltage,"late")
        self.assertTrue(torch.equal(a,b.flip(0)))

    def test_suffix_waits_for_open_and_close(self):
        k=F.pad(sample(2),(0,da.MORE))
        close=torch.zeros(t.VOCAB)
        close[7]=1.
        net=type("Reader",(),{"code":c.z.codebook(1),"ending":close})()
        valid=torch.ones(2,dtype=torch.bool)
        def step(code,mask=valid):
            mark=torch.tensor([code]*2)
            x=F.one_hot(mark,65).float()
            log=options(k[:,:da.BASE],mark.tolist(),mask.tolist())
            view,tail=da.advance(k,x,mask,net,log)
            k[:,da.BASE:]=tail
            return view[:,:c.z.FEATURES]
        self.assertFalse(step(7).any())
        self.assertFalse(k[:,-1].any())
        k[:,da.BASE-1]=1.
        self.assertFalse(step(5).any())
        self.assertFalse(step(7,torch.tensor([True,False])).any())
        self.assertEqual(k[:,-1].tolist(),[1.,0.])
        seen=step(5)
        self.assertTrue(seen[0].any() and not seen[1].any())
        self.assertTrue(torch.equal(seen,step(0)))
        self.assertFalse(k[:,da.BASE:].any())

    def test_stable_teaching(self):
        scene=next(w.record(True))
        self.assertEqual(len(scene["rows"]),12*16)
        self.assertEqual(scene["lamp"].shape,scene["valid"].shape)
        self.assertTrue(scene["valid"][:,-1].all())
        self.assertFalse(scene["lamp"][:,-1].any())
        self.assertEqual(len(set(x.label for x in w.LEARN+w.TRANSFER)),20)
        self.assertEqual(sum(r.true for r in w.LEARN),6)
        self.assertEqual(sum(r.true for r in w.TRANSFER),4)
        for group in (4,6,8,10):
            p,q=scene["rows"][16*group],scene["rows"][16*(group+1)]
            self.assertEqual(p["wording"].split(".")[0],q["wording"].split(".")[0])
            self.assertNotEqual(p["desired"],q["desired"])

    def test_fit_uses_only_decisive_pairs(self):
        g=torch.Generator().manual_seed(560)
        x=torch.randn(32,10,generator=g)
        y=torch.tensor([[1.],[-1.],[0.],[1.]]*8)
        case=torch.zeros(32,c.CODE_WIDTH)
        case[:,:10]=x
        a,b,k=f.fit(case,y)
        case[y[:,0]==0]=-101.
        d,e,m=f.fit(case,y)
        self.assertTrue(torch.equal(a,d))
        self.assertTrue(torch.equal(b,e))
        self.assertEqual(k,m)
        self.assertGreater(k,0.)

    def test_line_current_frozen_on_invalid(self):
        key=sample(2)
        key[:,c.BASE+t.CONTACTS:]=.5
        x=options(key,[0,0],[False,False])
        tail,_,v=c.resolve(key,torch.zeros(2,dtype=torch.bool),key.new_ones(2,1),
                     x,key.new_ones(2,1),"always")
        self.assertTrue(torch.equal(tail,key[:,t.PREVIOUS:]))
        self.assertFalse(v.any())


if __name__=="__main__":
    unittest.main()
