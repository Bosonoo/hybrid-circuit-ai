"""INVITER. Foreground and source invariants."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inviter_cases import deck,HELD,tokens,exercise,EXAMPLES
from inviter_cell import split_again
from invite_cell import adjust,Invitation,Lights,TAGS,LENGTH
from inviter_fit import LOCK,freeze,order,new,raw_weights
from invite_fit import new as ordinary

class Revision(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(deck()),96)
        self.assertTrue(all(tokens(a)==tokens(b) for a,b in HELD[8:]))
        self.assertEqual(sum(map(len,exercise())),48*16)
        train,exam,s=freeze()
        self.assertEqual(s,LOCK)
        self.assertEqual((len(train),len(exam)),(48,24))
        for lines,forms in ((train,deck()),(exam,HELD)):
            entries={x[k] for x in lines for k in ("intro","write","read","side","revision","later","stop")}
            self.assertFalse(entries&{z for pair in forms for z in pair})

    def test_answer_mass(self):
        torch.manual_seed(2)
        old=torch.randn(1000,4).softmax(-1)
        scope=torch.randn(1000)
        want=torch.randn(1000)
        after=adjust(old,scope,want)
        x=split_again(after,scope,torch.randn(1000))
        self.assertTrue(torch.equal(x[scope<=0],old[scope<=0]))
        self.assertTrue(torch.equal(x[:,::2],after[:,::2]))
        self.assertTrue(torch.allclose(x[:,1]+x[:,3],after[:,1]+after[:,3],atol=1.e-6,rtol=0.))
        self.assertTrue((x>=0.).all())

    def test_given_a_request_source_can_change(self):
        data=torch.tensor([[.001,.98,.009,.01],[.001,.01,.009,.98]])
        z=split_again(data,torch.full((2,),15.),torch.tensor([-15.,15.]))
        self.assertListEqual(z.argmax(-1).tolist(),[3,1])
        self.assertTrue((z.max(-1).values>.65).all())

    def test_quiet_cannot_be_spent(self):
        old=torch.tensor([[0.,.1,.9,.0]])
        after=split_again(old,torch.tensor([30.]),torch.tensor([-30.]))
        self.assertEqual(float(after[0,2]),float(old[0,2]))
        self.assertLess(float(after[0,3]),.11)

    def test_initial(self):
        for i in (1,2,3):
            self.assertEqual(raw_weights(new(i)),raw_weights(ordinary(i)))
            s=order(i)
            self.assertEqual(tuple(s.shape),(768,64))
            self.assertTrue(((s[:,:32]%41>=2)&(s[:,:32]%41<34)).all())
            self.assertFalse(((s[:,32:]%41>=2)&(s[:,32:]%41<34)).any())
        x=Lights(torch.softmax(torch.randn(5,4),-1),torch.randn(5,TAGS),
                 torch.randint(0,4096,(5,LENGTH)))
        y,g,_=Invitation()(x)
        self.assertTrue(torch.equal(x.menu,split_again(y,g,torch.randn(5))))


if __name__=="__main__":
    unittest.main()
