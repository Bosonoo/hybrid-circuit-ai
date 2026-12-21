"""Return tests for context, labels, time and the unseen bank."""
import unittest
import torch
from relevance_fit import LOCK,new,freeze,order
from relevance_cell import CHARGES,VISIBLE
from relevance_cases import N,MODES,LESSONS


class Checks(unittest.TestCase):
    def test_seal(self):
        data,exams,old,key=freeze()
        self.assertEqual(key,LOCK)
        self.assertEqual([len(x) for x in (data,exams["held"],exams["reuse"],old)],[1536,24,24,24])
        for j in range(N):
            r,s,a,b=data[j*len(MODES):j*len(MODES)+4]
            self.assertEqual(r,s)
            self.assertEqual(a[:2],b[:2])
            self.assertNotEqual(a[2][0],b[2][0])
            self.assertEqual(a[3][0],b[3][0])
            self.assertNotEqual(a[1][2],b[3][2])
        self.assertEqual(order(1).shape,(1152,32))
        self.assertTrue(torch.equal(order(1).view(-1,LESSONS).sort(1).values[0],torch.arange(LESSONS)))

    def test_temporal_effect(self):
        a,b=new(1,"lasting"),new(1,"instant")
        prior=torch.randn(7,CHARGES)
        x=torch.randn(7,VISIBLE)
        ids=torch.randint(8,4000,(7,9))
        old=torch.randn(7,4)
        with torch.no_grad():
            for m in (a,b):
                self.assertTrue(torch.equal(m.advance(old,x,ids,prior)[0],old))
                m.destination.weight.fill_(.11)
            self.assertTrue(torch.equal(a.advance(old,x,ids,0*prior)[0],
                                         b.advance(old,x,ids,0*prior)[0]))
            out=a.advance(old,x,ids,prior)[0]
            other=a.advance(old,x,ids,prior.roll(1,0))[0]
            self.assertFalse(torch.equal(out,other))
            self.assertTrue(torch.equal(b.advance(old,x,ids,prior)[0],b.advance(old,x,ids,-prior)[0]))
            self.assertTrue(torch.allclose(a.advance(old,x,ids,prior)[0],a.advance(
                      old,x,torch.cat((ids,torch.zeros(7,5,dtype=torch.long)),1),prior)[0],atol=2e-6))

    def test_no_future(self):
        m=new(3,"lasting")
        with torch.no_grad():
            m.destination.weight.normal_()
            old=torch.randn(5,4,4)
            ids=torch.randint(8,4000,(5,4,10))
            x=torch.randn(5,4,VISIBLE)
            changed=x.clone()
            changed[:,2:]+=5.
            before=m(old,x,ids)
            after=m(old,changed,ids)
            self.assertTrue(torch.equal(before[:,:2],after[:,:2]))
            self.assertFalse(torch.equal(before[:,2:],after[:,2:]))


if __name__=="__main__":
    unittest.main()
