"""No voltage from a held request without previous speech and a valid observation."""
import unittest
import torch
import assembly
import tether as t
from tether_exam import exchange


class Cases(unittest.TestCase):
    def test_voice(self):
        self.assertIs(assembly.architecture("rehearse_tether"),t.Tether)
        hold=t.Sustain()
        self.assertEqual(hold.response.numel(),64350)
        with torch.no_grad():
            hold.response[3,33,-1]=1.
        old=torch.zeros(7,t.K)
        old[1:,3]=-1.
        old[0,3]=1.
        old[-1,3]=0.
        after=old.clone()
        after[0]=0.
        after[3]=0.
        after[3,4]=1.
        trace=torch.zeros(7,t.WINDOW)
        valid=torch.tensor([1,1,0,1,1,1,1],dtype=torch.bool)
        now=torch.zeros(7,t.p.t.VOCAB)
        now[3,0]=1.
        base=torch.zeros_like(now)
        base[0,4]=1.
        base[4,9]=1.
        power=torch.tensor([1.,0.,0.,0.,1.,0.,0.])[:,None]
        more,spoken,v=t.continue_voice(old,after,trace,valid,now,base,power,hold)
        self.assertEqual(more[0,3],-1.)
        self.assertEqual(spoken.argmax(1).tolist(),[4,33,0,0,9,33,0])
        self.assertEqual(v.flatten().tolist(),[1.,1.,0.,0.,1.,1.,0.])
        self.assertTrue(torch.equal(more[2],old[2]))
        self.assertTrue(torch.equal(more[3],after[3]))
        self.assertEqual(more[4].abs().sum(),0.)
        with torch.no_grad():
            hold.response.zero_()
        more,spoken,v=t.continue_voice(old,after,trace,valid,now,base,power,hold)
        self.assertTrue(torch.equal(v,power))
        self.assertTrue(torch.equal(spoken,base))
        self.assertEqual(more[1].abs().sum(),0.)

    def test_memory_swap_only(self):
        from collections import namedtuple
        state=namedtuple("State",["lkey","vo"])
        z=state(torch.randn(3,t.p.WIDTH+t.K),torch.randn(3,65))
        other=exchange(z,"cat","friend")
        self.assertIs(z.vo,other.vo)
        self.assertTrue(torch.equal(exchange(other,"cat","friend").lkey,z.lkey))
        for base in [t.p.t.PREVIOUS,t.p.d.BASE]:
            left=z.lkey[:,base:base+t.p.t.CONTACTS].view(3,t.K,-1)
            right=other.lkey[:,base:base+t.p.t.CONTACTS].view(3,t.K,-1)
            self.assertTrue(torch.equal(right,left[:,[0,4,2,3,1,5]]))


if __name__=="__main__":
    unittest.main()
