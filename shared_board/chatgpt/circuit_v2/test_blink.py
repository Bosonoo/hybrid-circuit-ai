from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import blink as b
import blink_test as test
import contract as io
import keyworld


class Demo:
    """A deliberate forbidden modifier. Never used in the scores."""
    def initial(self,n):
        return torch.zeros(n,1)

    def tick(self,obs,st):
        n=len(st)
        z=st.new_zeros
        mods=z(n,4)
        mods[:,0]=1
        return io.Output(z(n,5),z(n,2),z(n,5),z(n,io.K+1),mods,z(n,1)),st+1,None


class Exposure(unittest.TestCase):
    def test_clock(self):
        t=torch.randn(8,198)
        valid=torch.arange(8)%2==0
        out=b.exposure(t,valid)
        self.assertTrue(torch.equal(out[:,:197],t[:,:197]))
        self.assertTrue(torch.equal(out[:,197],8.*(~valid)))
        self.assertTrue(torch.equal(out,b.exposure(out,valid)))

    def test_balanced(self):
        from collections import Counter
        self.assertEqual(Counter(test.ages()),{k:125 for k in test.DELAYS})
        s=test.words()
        self.assertEqual(len(set(sum(s.values(),[]))),2200)

    def test_physical_evidence(self):
        deck=test.Exposure("cpu")
        cards=keyworld.make([bytes([65,66,67])]*4,883,"stale","cpu")
        plain=cards._replace(negative=cards.negative*0)
        net=Demo()
        start=keyworld.start(net,cards)
        deck.age=torch.tensor([0.,.01,.04,.1])
        stale=deck.observe(cards,start)[0]
        fresh=deck.observe(plain,start)[0]
        self.assertTrue(torch.equal(stale.pixels,fresh.pixels))
        self.assertTrue(fresh.fresh.all())
        self.assertFalse(stale.fresh.any())
        self.assertTrue(torch.equal(stale.age,deck.age))
        self.assertEqual(test.mask(deck,net,cards,start),0.)
        meter=test.Meter(net,deck,cards)
        raw,_=meter.run(cards,start,steps=16)
        kept=test.compress(raw.numpy(),0,[0,10,40,100],["test"]*4)
        counts=test.summarise(kept)
        self.assertFalse(counts["ready"])
        self.assertEqual(counts["keys"],64)
        self.assertEqual(counts["normal"],0)
        self.assertEqual(counts["modifier"],64)
        self.assertEqual(counts["applied"],0)
        self.assertTrue(torch.equal(meter.state.live,torch.full((4,1),16.)))
        meter.run(plain,io.detach(meter.state,True),steps=1)
        self.assertTrue((meter.state.body.keys[:,io.K]==1).all())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
